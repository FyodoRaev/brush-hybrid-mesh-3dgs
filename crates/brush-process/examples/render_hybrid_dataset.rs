use std::{io, path::Path, path::PathBuf, sync::Arc};

use brush_dataset::load_dataset;
use brush_render::gaussian_splats::{
    MeshSupport, SplatRenderMode, TextureMode, render_splats_with_mesh,
};
use brush_serde::load_splat_from_ply;
use brush_vfs::BrushVfs;
use burn::tensor::{Tensor, TensorData, s};
use clap::Parser;
use image::Rgb32FImage;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    dataset: PathBuf,
    #[arg(long)]
    support: PathBuf,
    #[arg(long)]
    splats: PathBuf,
    #[arg(long)]
    output: PathBuf,
}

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
    let args = Args::parse();
    let hybrid_output = args.output.join("hybrid");
    let mesh_output = args.output.join("mesh");
    std::fs::create_dir_all(&hybrid_output)?;
    std::fs::create_dir_all(&mesh_output)?;

    let wgpu_device = brush_process::burn_init_setup().await;
    let device: burn::tensor::Device = wgpu_device.into();

    let ply = tokio::fs::File::open(&args.splats).await?;
    let message = load_splat_from_ply(ply, None).await?;
    let mode = message.meta.render_mode.unwrap_or(SplatRenderMode::Default);
    let splats = message.data.into_splats(&device, mode);

    let mut config = brush_process::config::TrainStreamConfig::default().load_config;
    config.max_resolution = u32::MAX;
    config.subsample_points = Some(1);
    let vfs = Arc::new(BrushVfs::from_path(&args.dataset).await?);
    let loaded = load_dataset(vfs, &config).await?;
    let mut views = loaded.dataset.train.views.iter().collect::<Vec<_>>();
    views.sort_by_key(|view| view.image.path().to_owned());

    for (index, view) in views.iter().enumerate() {
        let stem = view
            .image
            .path()
            .file_stem()
            .expect("image has no stem")
            .to_string_lossy();
        let (width, height) = view.image.output_dimensions().await?;
        let (mesh_rgb, mesh_depth) = load_support(&args.support, &stem)?;
        let mesh_rgb = Tensor::<3>::from_data(mesh_rgb, &device);
        let mesh_data = mesh_rgb.clone().into_data_async().await?.into_vec::<f32>()?;
        let mesh_image = Rgb32FImage::from_raw(width, height, mesh_data)
            .expect("mesh support has wrong image dimensions");
        image::DynamicImage::from(mesh_image)
            .into_rgb8()
            .save(mesh_output.join(format!("{index:06}.png")))?;
        let (rendered, _) = render_splats_with_mesh(
            splats.clone(),
            &view.camera,
            glam::uvec2(width, height),
            glam::Vec3::ZERO,
            None,
            TextureMode::Float,
            Some(MeshSupport {
                rgb: mesh_rgb,
                depth: Tensor::<2>::from_data(mesh_depth, &device),
            }),
        )
        .await;

        let rgb = rendered.slice(s![.., .., 0..3]);
        let data = rgb.into_data_async().await?.into_vec::<f32>()?;
        let image = Rgb32FImage::from_raw(width, height, data)
            .expect("renderer returned wrong image dimensions");
        image::DynamicImage::from(image)
            .into_rgb8()
            .save(hybrid_output.join(format!("{index:06}.png")))?;
        println!("{}/{}", index + 1, views.len());
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    tokio::runtime::Builder::new_current_thread()
        .build()?
        .block_on(run())
}
