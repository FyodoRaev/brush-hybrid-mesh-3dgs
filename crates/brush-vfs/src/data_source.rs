use crate::{BrushVfs, VfsConstructError};
use std::{fmt, path::Path, str::FromStr, sync::Arc};

#[derive(Clone, Debug)]
pub struct DataSource(String);

impl FromStr for DataSource {
    type Err = String;

    fn from_str(path: &str) -> Result<Self, Self::Err> {
        Ok(Self(path.to_owned()))
    }
}

impl fmt::Display for DataSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl DataSource {
    pub async fn into_vfs(self) -> Result<Arc<BrushVfs>, VfsConstructError> {
        Ok(Arc::new(BrushVfs::from_path(Path::new(&self.0)).await?))
    }
}

pub type DataSourceError = VfsConstructError;
