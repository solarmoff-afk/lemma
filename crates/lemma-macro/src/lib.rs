#![forbid(unsafe_code)]

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use proc_macro::TokenStream;
use quote::quote;
use syn::{parse_macro_input, LitStr};

/// Импортирует Wavefront `.obj` на этапе компиляции и разворачивается в `lemma_core::MeshRaw`.
///
/// Путь указывается относительно `CARGO_MANIFEST_DIR` вызывающего крейта (или абсолютный).
#[proc_macro]
pub fn import_obj(input: TokenStream) -> TokenStream {
    let path_lit = parse_macro_input!(input as LitStr);

    match expand_import_obj(&path_lit) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn expand_import_obj(path_lit: &LitStr) -> syn::Result<proc_macro2::TokenStream> {
    let rel_path = path_lit.value();
    let abs_path = resolve_path(&rel_path, path_lit.span())?;

    let file = File::open(&abs_path).map_err(|err| {
        syn::Error::new(
            path_lit.span(),
            format!("failed to open OBJ file '{}': {err}", abs_path.display()),
        )
    })?;

    let mut reader = BufReader::new(file);
    let load_options = tobj::LoadOptions {
        single_index: true,
        triangulate: true,
        ignore_points: true,
        ignore_lines: true,
        ..Default::default()
    };

    // Игнорируем внешние .mtl, т.к. материалы пока не используются
    let (models, _) =
        tobj::load_obj_buf(&mut reader, &load_options, |_| Ok(Default::default())).map_err(
            |err| {
                syn::Error::new(
                    path_lit.span(),
                    format!("failed to parse OBJ file '{}': {err}", abs_path.display()),
                )
            },
        )?;

    if models.is_empty() {
        return Err(syn::Error::new(
            path_lit.span(),
            format!("OBJ file '{}' contains no meshes", abs_path.display()),
        ));
    }

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();

    for model in models {
        let mesh = model.mesh;
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        if mesh.positions.len() % 3 != 0 {
            return Err(syn::Error::new(
                path_lit.span(),
                "invalid OBJ vertex positions buffer length",
            ));
        }

        let vertex_offset = positions.len() as u32;
        let local_vertex_count = mesh.positions.len() / 3;

        let local_positions: Vec<[f32; 3]> = mesh
            .positions
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();

        let local_uvs: Vec<[f32; 2]> = if mesh.texcoords.len() == local_vertex_count * 2 {
            mesh.texcoords
                .chunks_exact(2)
                .map(|c| [c[0], c[1]])
                .collect()
        } else {
            vec![[0.0_f32, 0.0_f32]; local_vertex_count]
        };

        let local_normals: Vec<[f32; 3]> = if mesh.normals.len() == local_vertex_count * 3 {
            mesh.normals
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect()
        } else {
            compute_smooth_normals(&local_positions, &mesh.indices)
        };

        positions.extend(local_positions);
        normals.extend(local_normals);
        uvs.extend(local_uvs);
        indices.extend(mesh.indices.into_iter().map(|idx| idx + vertex_offset));
    }

    if positions.is_empty() || indices.is_empty() {
        return Err(syn::Error::new(
            path_lit.span(),
            format!(
                "OBJ file '{}' produced empty geometry",
                abs_path.display()
            ),
        ));
    }

    let pos_tokens = positions.iter().map(|[x, y, z]| quote!([#x, #y, #z]));
    let norm_tokens = normals.iter().map(|[x, y, z]| quote!([#x, #y, #z]));
    let uv_tokens = uvs.iter().map(|[u, v]| quote!([#u, #v]));
    let idx_tokens = indices.iter();

    let abs_path_str = abs_path.to_string_lossy().into_owned();

    Ok(quote! {{
        // Заставляет Cargo отслеживать изменения .obj файла для перекомпиляции
        const _LEMMA_OBJ_DEP: &[u8] = ::core::include_bytes!(#abs_path_str);
        ::lemma_core::MeshRaw {
            positions: ::std::vec![#(#pos_tokens),*],
            indices: ::std::vec![#(#idx_tokens),*],
            normals: ::std::vec![#(#norm_tokens),*],
            uvs: ::std::vec![#(#uv_tokens),*],
        }
    }})
}

fn resolve_path(raw: &str, span: proc_macro2::Span) -> syn::Result<PathBuf> {
    let path = Path::new(raw);
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }

    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").map_err(|err| {
        syn::Error::new(
            span,
            format!("CARGO_MANIFEST_DIR is not set ({err}); cannot resolve relative OBJ path"),
        )
    })?;

    Ok(PathBuf::from(manifest_dir).join(path))
}

fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0_f32; 3]; positions.len()];

    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (Some(&p0), Some(&p1), Some(&p2)) =
            (positions.get(i0), positions.get(i1), positions.get(i2))
        else {
            continue;
        };

        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];

        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];

        for idx in [i0, i1, i2] {
            acc[idx][0] += n[0];
            acc[idx][1] += n[1];
            acc[idx][2] += n[2];
        }
    }

    for n in &mut acc {
        let len_sq = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if len_sq > 1e-12 {
            let inv_len = 1.0 / len_sq.sqrt();
            n[0] *= inv_len;
            n[1] *= inv_len;
            n[2] *= inv_len;
        } else {
            *n = [0.0, 1.0, 0.0];
        }
    }

    acc
}
