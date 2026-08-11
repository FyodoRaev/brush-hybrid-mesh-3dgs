use std::{io, path::Path};

use burn::tensor::TensorData;
use tokio::io::AsyncReadExt;

use crate::load_image::LoadImage;

pub async fn load_mesh_support(
    image: &LoadImage,
    expected_size: (u32, u32),
) -> io::Result<(TensorData, TensorData)> {
    let stem = image
        .path()
        .file_stem()
        .and_then(|value| value.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "image has no file stem"))?;

    let read = |kind: &'static str| async move {
        let path = Path::new("mesh_support").join(format!("{stem}.{kind}.npy"));
        let mut bytes = Vec::new();
        image
            .vfs()
            .reader_at_path(&path)
            .await?
            .read_to_end(&mut bytes)
            .await?;
        Ok::<_, io::Error>(bytes)
    };

    let (rgb_bytes, depth_bytes) = tokio::try_join!(read("rgb"), read("depth"))?;
    let (rgb_shape, rgb_bytes) = parse_npy(&rgb_bytes, "|u1")?;
    let (depth_shape, depth_bytes) = parse_npy(&depth_bytes, "<f4")?;
    let (width, height) = expected_size;

    if rgb_shape != [height as usize, width as usize, 3]
        || depth_shape != [height as usize, width as usize]
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "mesh support for {stem} has shapes {rgb_shape:?}/{depth_shape:?}, expected [{height}, {width}, 3]/[{height}, {width}]"
            ),
        ));
    }

    let rgb = rgb_bytes
        .into_iter()
        .map(|value| value as f32 / 255.0)
        .collect::<Vec<_>>();
    let depth = depth_bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")))
        .collect::<Vec<_>>();

    Ok((
        TensorData::new(rgb, rgb_shape),
        TensorData::new(depth, depth_shape),
    ))
}

fn parse_npy(bytes: &[u8], expected_type: &str) -> io::Result<(Vec<usize>, Vec<u8>)> {
    if !bytes.starts_with(b"\x93NUMPY") || bytes.len() < 10 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid NPY file",
        ));
    }

    let (header_len, header_start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ if bytes.len() >= 12 => (
            u32::from_le_bytes(bytes[8..12].try_into().expect("four-byte header length")) as usize,
            12,
        ),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated NPY header",
            ));
        }
    };
    let data_start = header_start + header_len;
    let header = std::str::from_utf8(
        bytes
            .get(header_start..data_start)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated NPY header"))?,
    )
    .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;

    if !header.contains(&format!("'descr': '{expected_type}'"))
        || !header.contains("'fortran_order': False")
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported NPY header: {header}"),
        ));
    }

    let shape = header
        .split("'shape': (")
        .nth(1)
        .and_then(|text| text.split(')').next())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "NPY shape missing"))?
        .split(',')
        .filter_map(|value| value.trim().parse().ok())
        .collect::<Vec<usize>>();
    let item_size = if expected_type == "|u1" { 1 } else { 4 };
    let data_len = shape.iter().product::<usize>() * item_size;
    let data = bytes
        .get(data_start..data_start + data_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated NPY data"))?;
    Ok((shape, data.to_vec()))
}
