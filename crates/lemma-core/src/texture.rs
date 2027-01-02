use crate::error::CoreError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl TextureId {
    pub(crate) fn index(self) -> usize {
        self.index as usize
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    Rgba8Srgb,
    Rgba8Unorm,
}

#[derive(Debug, Clone)]
pub struct TextureData {
    width: u32,
    height: u32,
    format: TextureFormat,
    pixels: Vec<u8>,
}

impl TextureData {
    pub fn new(
        width: u32,
        height: u32,
        format: TextureFormat,
        pixels: Vec<u8>,
    ) -> Result<Self, CoreError> {
        if width == 0 || height == 0 {
            return Err(CoreError::InvalidTexture(
                "texture dimensions must be non-zero".into(),
            ));
        }

        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| CoreError::InvalidTexture("texture size overflow".into()))?;

        if pixels.len() != expected {
            return Err(CoreError::InvalidTexture(format!(
                "expected {expected} RGBA bytes, got {}",
                pixels.len()
            )));
        }

        Ok(Self {
            width,
            height,
            format,
            pixels,
        })
    }

    /// Декодирует JPG/PNG байты в `TextureData`.
    pub fn from_bytes(bytes: &[u8], format: TextureFormat) -> Result<Self, CoreError> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| CoreError::InvalidTexture(format!("failed to decode image: {e}")))?
            .to_rgba8();
        let (width, height) = img.dimensions();
        Self::new(width, height, format, img.into_raw())
    }

    pub fn solid_color(rgba: [u8; 4], format: TextureFormat) -> Self {
        Self {
            width: 1,
            height: 1,
            format,
            pixels: rgba.to_vec(),
        }
    }

    pub fn checkerboard(
        width: u32,
        height: u32,
        tile_size: u32,
        a: [u8; 4],
        b: [u8; 4],
        format: TextureFormat,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let tile = tile_size.max(1);
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);

        for y in 0..h {
            for x in 0..w {
                let even = ((x / tile) + (y / tile)) % 2 == 0;
                pixels.extend_from_slice(if even { &a } else { &b });
            }
        }

        Self {
            width: w,
            height: h,
            format,
            pixels,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn format(&self) -> TextureFormat {
        self.format
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}

/// Набор из 6 граней для cubemap-скайбокса: [right, left, top, bottom, front, back].
#[derive(Debug, Clone)]
pub struct SkyBoxCubemap {
    pub faces: [TextureData; 6],
}

impl SkyBoxCubemap {
    pub fn from_faces(
        right: TextureData,
        left: TextureData,
        top: TextureData,
        bottom: TextureData,
        front: TextureData,
        back: TextureData,
    ) -> Result<Self, CoreError> {
        let w = right.width();
        let h = right.height();
        if w != h {
            return Err(CoreError::InvalidTexture(
                "skybox cubemap faces must be square".into(),
            ));
        }

        let faces = [right, left, top, bottom, front, back];
        for face in &faces {
            if face.width() != w || face.height() != h {
                return Err(CoreError::InvalidTexture(
                    "all 6 skybox faces must have identical dimensions".into(),
                ));
            }
        }

        Ok(Self { faces })
    }

    pub fn from_bytes(
        right: &[u8],
        left: &[u8],
        top: &[u8],
        bottom: &[u8],
        front: &[u8],
        back: &[u8],
    ) -> Result<Self, CoreError> {
        Self::from_faces(
            TextureData::from_bytes(right, TextureFormat::Rgba8Srgb)?,
            TextureData::from_bytes(left, TextureFormat::Rgba8Srgb)?,
            TextureData::from_bytes(top, TextureFormat::Rgba8Srgb)?,
            TextureData::from_bytes(bottom, TextureFormat::Rgba8Srgb)?,
            TextureData::from_bytes(front, TextureFormat::Rgba8Srgb)?,
            TextureData::from_bytes(back, TextureFormat::Rgba8Srgb)?,
        )
    }
}
