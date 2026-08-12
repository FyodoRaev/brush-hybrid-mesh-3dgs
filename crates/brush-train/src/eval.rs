#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use anyhow::Result;
use brush_dataset::scene::{sample_to_packed_data, view_to_sample_image};
use brush_loss::{ImageLossConfig, image_loss_eval};
use brush_render::camera::Camera;
use brush_render::gaussian_splats::{MeshSupport, Splats, render_splats_with_mesh};
use brush_render::{AlphaMode, RenderAux, TextureMode};
use burn::tensor::{Device, Int, Tensor, module::avg_pool2d, s};
use glam::Vec3;
use image::DynamicImage;

pub struct EvalSample {
    pub gt_img: DynamicImage,
    pub rendered: Tensor<3>,
    pub loss_map: Tensor<2>,
    pub psnr: Tensor<1>,
    pub ssim: Tensor<1>,
    pub render_aux: RenderAux,
}

pub async fn eval_stats(
    splats: Splats,
    gt_cam: &Camera,
    gt_img: DynamicImage,
    alpha_mode: AlphaMode,
    device: &Device,
) -> Result<EvalSample> {
    eval_stats_with_mesh(splats, gt_cam, gt_img, alpha_mode, device, None).await
}

pub async fn eval_stats_with_mesh(
    splats: Splats,
    gt_cam: &Camera,
    gt_img: DynamicImage,
    alpha_mode: AlphaMode,
    device: &Device,
    mesh: Option<MeshSupport>,
) -> Result<EvalSample> {
    let res = glam::uvec2(gt_img.width(), gt_img.height());

    let (gt_packed_data, _has_alpha) =
        sample_to_packed_data(view_to_sample_image(gt_img.clone(), alpha_mode));
    let gt_packed: Tensor<2, Int> = Tensor::from_data(gt_packed_data, device);

    // Render on reference black background.
    let (img, render_aux) = render_splats_with_mesh(
        splats,
        gt_cam,
        res,
        Vec3::ZERO,
        None,
        TextureMode::Float,
        mesh,
    )
    .await;
    let render_rgb = img.slice(s![.., .., 0..3]);

    // Simulate an 8-bit roundtrip for fair comparison.
    let render_rgb = (render_rgb * 255.0).round() / 255.0;
    let gt_rgb = brush_loss::unpack_gt_rgb(gt_packed.clone(), None);
    let error = (render_rgb.clone() - gt_rgb)
        .permute([2, 0, 1])
        .unsqueeze_dim(0);
    let patch_mean = avg_pool2d(error.clone(), [11, 11], [1, 1], [0, 0], false, false);
    let patch_mean_sq = avg_pool2d(error.powi_scalar(2), [11, 11], [1, 1], [0, 0], false, false);
    let loss_map = (patch_mean_sq - patch_mean.powi_scalar(2))
        .mean_dim(1)
        .reshape([res.y as usize - 10, res.x as usize - 10]);

    let cfg = |l1, ssim| ImageLossConfig {
        l1_weight: l1,
        ssim_weight: ssim,
        composite_bg: None,
        mask: false,
    };
    // MSE = mean(L1^2) since |a - b|^2 == (a - b)^2.
    let mse = image_loss_eval(render_rgb.clone(), gt_packed.clone(), cfg(1.0, 0.0))
        .powi_scalar(2)
        .mean();
    let psnr = mse.recip().log() * 10.0 / std::f32::consts::LN_10;
    let ssim = image_loss_eval(render_rgb.clone(), gt_packed, cfg(0.0, 1.0)).mean();

    Ok(EvalSample {
        gt_img,
        psnr,
        ssim,
        rendered: render_rgb,
        loss_map,
        render_aux,
    })
}

impl EvalSample {
    #[cfg(not(target_family = "wasm"))]
    pub async fn save_to_disk(&self, path: &Path) -> anyhow::Result<()> {
        self.save_to_disk_labeled(path, None).await
    }

    #[cfg(not(target_family = "wasm"))]
    pub async fn save_to_disk_with_splat_count(
        &self,
        path: &Path,
        splat_count: u32,
    ) -> anyhow::Result<()> {
        self.save_to_disk_labeled(path, Some(splat_count)).await
    }

    #[cfg(not(target_family = "wasm"))]
    async fn save_to_disk_labeled(
        &self,
        path: &Path,
        splat_count: Option<u32>,
    ) -> anyhow::Result<()> {
        use image::{GrayImage, Rgb32FImage};
        log::info!("Saving eval visualizations to disk.");
        let img = self.rendered.clone();
        let [h, w, _] = [img.dims()[0], img.dims()[1], img.dims()[2]];
        let data = img.clone().into_data_async().await?.into_vec::<f32>()?;
        let img: image::DynamicImage = Rgb32FImage::from_raw(w as u32, h as u32, data)
            .expect("Failed to create image from tensor")
            .into();
        let mut img = img.into_rgb8();
        if let Some(count) = splat_count {
            draw_splat_count(&mut img, count);
        }
        let parent = path.parent().expect("Eval must have a filename");
        tokio::fs::create_dir_all(parent).await?;
        let stem = path.file_stem().expect("Eval must have a file stem");
        let output = |kind| parent.join(format!("{}.{}.png", stem.to_string_lossy(), kind));

        self.gt_img.to_rgb8().save(output("gt"))?;
        img.save(output("hybrid"))?;

        let loss = self.loss_map.clone().clamp_min(0.0).sqrt();
        let [loss_h, loss_w] = loss.dims();
        let loss = loss.into_data_async().await?.into_vec::<f32>()?;
        let mut sorted = loss.clone();
        let p99_index = sorted.len() * 99 / 100;
        let p99 = sorted
            .select_nth_unstable_by(p99_index, f32::total_cmp)
            .1
            .max(1e-8);
        let loss_normalized = loss
            .iter()
            .map(|value| (value / p99).clamp(0.0, 1.0) * 255.0)
            .map(|value| value.round() as u8)
            .collect();
        let loss = loss
            .into_iter()
            .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        let loss = GrayImage::from_raw(loss_w as u32, loss_h as u32, loss)
            .expect("Failed to create loss-map image");
        let mut aligned_loss = GrayImage::new(w as u32, h as u32);
        image::imageops::replace(&mut aligned_loss, &loss, 5, 5);
        aligned_loss.save(output("loss"))?;
        let loss_normalized = GrayImage::from_raw(loss_w as u32, loss_h as u32, loss_normalized)
            .expect("Failed to create normalized loss-map image");
        let mut aligned_loss = GrayImage::new(w as u32, h as u32);
        image::imageops::replace(&mut aligned_loss, &loss_normalized, 5, 5);
        aligned_loss.save(output("loss_normalized"))?;
        Ok(())
    }
}

#[cfg(not(target_family = "wasm"))]
fn draw_splat_count(img: &mut image::RgbImage, count: u32) {
    let text = format!("N={count}");
    let scale = 3u32;
    let bar_h = 7 * scale + 8;
    for y in 0..bar_h.min(img.height()) {
        for x in 0..img.width() {
            img.put_pixel(x, y, image::Rgb([0, 0, 0]));
        }
    }
    for (char_i, ch) in text.chars().enumerate() {
        let glyph = match ch {
            'N' => [
                0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
            ],
            '=' => [0, 0b11111, 0, 0b11111, 0, 0, 0],
            '0' => [
                0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
            ],
            '1' => [
                0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
            ],
            '2' => [
                0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
            ],
            '3' => [
                0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
            ],
            '4' => [
                0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
            ],
            '5' => [
                0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110,
            ],
            '6' => [
                0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
            ],
            '7' => [
                0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
            ],
            '8' => [
                0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
            ],
            '9' => [
                0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110,
            ],
            _ => [0; 7],
        };
        let x0 = 4 + char_i as u32 * 6 * scale;
        for (row, bits) in glyph.into_iter().enumerate() {
            for col in 0..5u32 {
                if bits & (1 << (4 - col)) != 0 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let x = x0 + col * scale + dx;
                            let y = 4 + row as u32 * scale + dy;
                            if x < img.width() && y < img.height() {
                                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
                            }
                        }
                    }
                }
            }
        }
    }
}
