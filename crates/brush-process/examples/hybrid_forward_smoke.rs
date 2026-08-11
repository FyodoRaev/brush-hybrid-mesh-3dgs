use std::{env, io, path::Path, sync::Arc};

use brush_dataset::load_dataset;
use brush_render::gaussian_splats::{
    MeshSupport, SplatRenderMode, TextureMode, render_splats_with_mesh,
};
use brush_train::{eval::EvalSample, to_init_splats};
use brush_vfs::BrushVfs;
use burn::tensor::{Tensor, TensorData, s};

fn read_npy(path: &Path, expected_type: &str) -> io::Result<(Vec<usize>, Vec<u8>)> {
    let bytes = std::fs::read(path)?;
    if !bytes.starts_with(b"\x93NUMPY") || bytes.len() < 10 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid NPY"));
    }
    let (header_len, header_start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            12,
        ),
    };
    let data_start = header_start + header_len;
    let header = std::str::from_utf8(&bytes[header_start..data_start]).unwrap();
    if !header.contains(&format!("'descr': '{expected_type}'")) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "wrong NPY type"));
    }
    let shape = header
        .split("'shape': (")
        .nth(1)
        .and_then(|text| text.split(')').next())
        .unwrap()
        .split(',')
        .filter_map(|value| value.trim().parse().ok())
        .collect();
    Ok((shape, bytes[data_start..].to_vec()))
}

fn load_support(root: &Path, stem: &str) -> io::Result<(TensorData, TensorData)> {
    let (rgb_shape, rgb) = read_npy(&root.join(format!("{stem}.rgb.npy")), "|u1")?;
    let (depth_shape, depth) = read_npy(&root.join(format!("{stem}.depth.npy")), "<f4")?;
    let rgb = rgb
        .into_iter()
        .map(|value| value as f32 / 255.0)
        .collect::<Vec<_>>();
    let depth = depth
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    Ok((
        TensorData::new(rgb, rgb_shape),
        TensorData::new(depth, depth_shape),
    ))
}

async fn run() -> anyhow::Result<()> {
    let dataset = env::var("BRUSH_DATASET")?;
    let support = env::var("BRUSH_MESH_SUPPORT")?;
    let output = env::var("BRUSH_OUTPUT").unwrap_or_else(|_| "/tmp/hybrid_forward.png".into());
    let wgpu_device = brush_process::burn_init_setup().await;
    let device: burn::tensor::Device = wgpu_device.into();

    let mut config = brush_process::config::TrainStreamConfig::default().load_config;
    config.max_frames = Some(1);
    config.max_resolution = 2412;
    config.subsample_points = Some(1000);

    let vfs = Arc::new(BrushVfs::from_path(Path::new(&dataset)).await?);
    let loaded = load_dataset(vfs, &config).await?;
    let view = loaded.dataset.train.views[0].clone();
    let gt = view.image.load().await?;
    let stem = view.image.path().file_stem().unwrap().to_string_lossy();
    let (mesh_rgb, mesh_depth) = load_support(Path::new(&support), &stem)?;
    let mesh_rgb = Tensor::<3>::from_data(mesh_rgb, &device);
    let mesh_depth = Tensor::<2>::from_data(mesh_depth, &device);

    let points = loaded.init_splat.expect("COLMAP points are required").data;
    let splats = to_init_splats(points, SplatRenderMode::Default, &device);
    let size = glam::uvec2(gt.width(), gt.height());
    let (rendered, render_aux) = render_splats_with_mesh(
        splats,
        &view.camera,
        size,
        glam::Vec3::ZERO,
        None,
        TextureMode::Float,
        Some(MeshSupport {
            rgb: mesh_rgb,
            depth: mesh_depth,
        }),
    )
    .await;

    let sample = EvalSample {
        gt_img: gt,
        rendered: rendered.slice(s![.., .., 0..3]),
        psnr: Tensor::zeros([1], &device),
        ssim: Tensor::zeros([1], &device),
        render_aux,
    };
    sample.save_to_disk(Path::new(&output)).await?;
    println!("Saved {output}");
    Ok(())
}

fn main() -> anyhow::Result<()> {
    tokio::runtime::Builder::new_current_thread()
        .build()?
        .block_on(run())
}
