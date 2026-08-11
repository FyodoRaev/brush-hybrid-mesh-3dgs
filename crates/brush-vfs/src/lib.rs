mod data_source;

use path_clean::PathClean;
use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
};
use thiserror::Error;
use tokio::io::{AsyncBufRead, AsyncRead, AsyncReadExt};

pub use data_source::{DataSource, DataSourceError};

pub trait SendNotWasm: Send {}
impl<T: Send> SendNotWasm for T {}

pub trait DynRead: AsyncBufRead + Send + Unpin {}
impl<T: AsyncBufRead + Send + Unpin> DynRead for T {}

#[derive(Debug, Eq, PartialEq, Hash)]
struct PathKey(String);

impl PathKey {
    fn new(path: &Path) -> Self {
        let key = path.clean().to_string_lossy().to_lowercase().replace('\\', "/");
        Self(if key.starts_with('/') { key } else { format!("/{key}") })
    }
}

#[derive(Debug, Error)]
pub enum VfsConstructError {
    #[error("I/O error while opening dataset")]
    Io(#[from] io::Error),
    #[error("dataset source must be a directory: {0}")]
    NotDirectory(PathBuf),
}

#[derive(Debug)]
pub struct BrushVfs {
    lookup: HashMap<PathKey, PathBuf>,
    base_path: PathBuf,
}

impl BrushVfs {
    pub async fn from_path(dir: &Path) -> Result<Self, VfsConstructError> {
        if !dir.is_dir() {
            return Err(VfsConstructError::NotDirectory(dir.to_path_buf()));
        }

        let mut files = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(path) = stack.pop() {
            let mut entries = tokio::fs::read_dir(&path).await?;
            while let Some(entry) = entries.next_entry().await? {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some() {
                    files.push(path.strip_prefix(dir).map_err(io::Error::other)?.to_path_buf());
                }
            }
        }

        let lookup = files
            .into_iter()
            .filter(|path| !path.components().any(|c| c.as_os_str() == "__MACOSX"))
            .map(|path| (PathKey::new(&path), path))
            .collect();

        Ok(Self {
            lookup,
            base_path: dir.to_path_buf(),
        })
    }

    pub fn file_count(&self) -> usize {
        self.lookup.len()
    }

    pub fn file_paths(&self) -> impl Iterator<Item = PathBuf> + '_ {
        self.lookup.values().cloned()
    }

    pub fn files_with_extension<'a>(
        &'a self,
        extension: &'a str,
    ) -> impl Iterator<Item = PathBuf> + 'a {
        self.lookup.values().filter(move |path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
        }).cloned()
    }

    pub fn files_ending_in<'a>(&'a self, suffix: &str) -> impl Iterator<Item = &'a Path> + 'a {
        let suffix = suffix.to_lowercase().replace('\\', "/");
        self.lookup
            .iter()
            .filter(move |(key, _)| key.0.ends_with(&suffix))
            .map(|(_, path)| path.as_path())
    }

    pub fn iter_files(&self) -> impl Iterator<Item = &Path> {
        self.lookup.values().map(PathBuf::as_path)
    }

    pub fn base_path(&self) -> Option<PathBuf> {
        Some(self.base_path.clone())
    }

    pub async fn reader_at_path(&self, path: &Path) -> io::Result<Box<dyn DynRead>> {
        let key = PathKey::new(path);
        let relative = self.lookup.get(&key).or_else(|| {
            let absolute = path.strip_prefix(&self.base_path).ok()?;
            self.lookup.get(&PathKey::new(absolute))
        }).ok_or_else(|| io::Error::new(
            io::ErrorKind::NotFound,
            format!("file not found in dataset: {}", path.display()),
        ))?;

        let file = tokio::fs::File::open(self.base_path.join(relative)).await?;
        Ok(Box::new(tokio::io::BufReader::with_capacity(5 * 1024 * 1024, file)))
    }
}

pub async fn read_until_parsed<R, T>(
    reader: &mut R,
    chunk_size: usize,
    mut parse: impl FnMut(&[u8]) -> Option<T>,
) -> io::Result<Option<T>>
where
    R: AsyncRead + Unpin,
{
    let mut data = Vec::new();
    let mut chunk = vec![0; chunk_size];
    loop {
        let count = reader.read(&mut chunk).await?;
        data.extend_from_slice(&chunk[..count]);
        if let Some(value) = parse(&data) {
            return Ok(Some(value));
        }
        if count == 0 {
            return Ok(None);
        }
    }
}
