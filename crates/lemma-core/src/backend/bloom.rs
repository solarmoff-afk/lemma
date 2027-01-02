use std::borrow::Cow;

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ThresholdUniform {
    threshold: f32,
    knee: f32,
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct BlurUniform {
    direction: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CompUniform {
    intensity: f32,
    _pad: [f32; 3],
}

pub(super) struct BloomPass {
    half_w: u32,
    half_h: u32,

    _input_tex: wgpu::Texture,
    pub input_view: wgpu::TextureView,
    _ping_tex: wgpu::Texture,
    ping_view: wgpu::TextureView,
    _pong_tex: wgpu::Texture,
    pong_view: wgpu::TextureView,

    sampler: wgpu::Sampler,

    thresh_buf: wgpu::Buffer,
    blur_h_buf: wgpu::Buffer,
    blur_v_buf: wgpu::Buffer,
    comp_buf: wgpu::Buffer,

    src_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,

    bright_bg: wgpu::BindGroup,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    comp_bg: wgpu::BindGroup,

    bright_pipe: wgpu::RenderPipeline,
    blur_pipe: wgpu::RenderPipeline,
    comp_pipe: wgpu::RenderPipeline,
}

impl BloomPass {
    pub(super) fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let half_w = (width / 2).max(1);
        let half_h = (height / 2).max(1);
        let rgba = wgpu::TextureFormat::Rgba8Unorm;

        let (_input_tex, input_view) =
            create_tex(device, "lemma-bloom-input", width, height, color_format);
        let (_ping_tex, ping_view) = create_tex(device, "lemma-bloom-ping", half_w, half_h, rgba);
        let (_pong_tex, pong_view) = create_tex(device, "lemma-bloom-pong", half_w, half_h, rgba);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let thresh_buf = make_buf::<ThresholdUniform>(device, "lemma-bloom-thresh");
        let blur_h_buf = make_buf::<BlurUniform>(device, "lemma-bloom-blur-h");
        let blur_v_buf = make_buf::<BlurUniform>(device, "lemma-bloom-blur-v");
        let comp_buf = make_buf::<CompUniform>(device, "lemma-bloom-comp");

        let src_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-bloom-src-bgl"),
            entries: &[uniform_entry(0), tex_entry(1), sampler_entry(2)],
        });
        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lemma-bloom-comp-bgl"),
            entries: &[
                uniform_entry(0),
                tex_entry(1),
                tex_entry(2),
                sampler_entry(3),
            ],
        });

        let bright_bg = make_src_bg(device, &src_bgl, &thresh_buf, &input_view, &sampler);
        let blur_h_bg = make_src_bg(device, &src_bgl, &blur_h_buf, &ping_view, &sampler);
        let blur_v_bg = make_src_bg(device, &src_bgl, &blur_v_buf, &pong_view, &sampler);
        let comp_bg = make_comp_bg(
            device,
            &comp_bgl,
            &comp_buf,
            &input_view,
            &ping_view,
            &sampler,
        );

        let bright_pipe =
            make_pipe(device, &src_bgl, include_str!("../shaders/bloom_bright.wgsl"), "fs_bright", rgba, "bloom-bright");
        let blur_pipe =
            make_pipe(device, &src_bgl, include_str!("../shaders/bloom_blur.wgsl"), "fs_blur", rgba, "bloom-blur");
        let comp_pipe = make_pipe(
            device,
            &comp_bgl,
            include_str!("../shaders/bloom_comp.wgsl"),
            "fs_comp",
            color_format,
            "bloom-comp",
        );

        Self {
            half_w,
            half_h,
            _input_tex,
            input_view,
            _ping_tex,
            ping_view,
            _pong_tex,
            pong_view,
            sampler,
            thresh_buf,
            blur_h_buf,
            blur_v_buf,
            comp_buf,
            src_bgl,
            comp_bgl,
            bright_bg,
            blur_h_bg,
            blur_v_bg,
            comp_bg,
            bright_pipe,
            blur_pipe,
            comp_pipe,
        }
    }

    pub(super) fn resize(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        color_format: wgpu::TextureFormat,
    ) {
        self.half_w = (width / 2).max(1);
        self.half_h = (height / 2).max(1);
        let rgba = wgpu::TextureFormat::Rgba8Unorm;

        let (it, iv) = create_tex(device, "lemma-bloom-input", width, height, color_format);
        let (pt, pv) = create_tex(device, "lemma-bloom-ping", self.half_w, self.half_h, rgba);
        let (qt, qv) = create_tex(device, "lemma-bloom-pong", self.half_w, self.half_h, rgba);

        self._input_tex = it;
        self.input_view = iv;
        self._ping_tex = pt;
        self.ping_view = pv;
        self._pong_tex = qt;
        self.pong_view = qv;

        self.bright_bg = make_src_bg(
            device,
            &self.src_bgl,
            &self.thresh_buf,
            &self.input_view,
            &self.sampler,
        );
        self.blur_h_bg = make_src_bg(
            device,
            &self.src_bgl,
            &self.blur_h_buf,
            &self.ping_view,
            &self.sampler,
        );
        self.blur_v_bg = make_src_bg(
            device,
            &self.src_bgl,
            &self.blur_v_buf,
            &self.pong_view,
            &self.sampler,
        );
        self.comp_bg = make_comp_bg(
            device,
            &self.comp_bgl,
            &self.comp_buf,
            &self.input_view,
            &self.ping_view,
            &self.sampler,
        );
    }

    pub(super) fn record(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
    ) {
        let thresh = ThresholdUniform {
            threshold: 0.62,
            knee: 0.25,
            _pad: [0.0, 0.0],
        };
        let inv_w = 1.0 / self.half_w as f32;
        let inv_h = 1.0 / self.half_h as f32;
        let blur_h = BlurUniform {
            direction: [inv_w * 1.4, 0.0],
            _pad: [0.0, 0.0],
        };
        let blur_v = BlurUniform {
            direction: [0.0, inv_h * 1.4],
            _pad: [0.0, 0.0],
        };
        let comp = CompUniform {
            intensity: 0.90,
            _pad: [0.0; 3],
        };

        queue.write_buffer(&self.thresh_buf, 0, bytemuck::bytes_of(&thresh));
        queue.write_buffer(&self.blur_h_buf, 0, bytemuck::bytes_of(&blur_h));
        queue.write_buffer(&self.blur_v_buf, 0, bytemuck::bytes_of(&blur_v));
        queue.write_buffer(&self.comp_buf, 0, bytemuck::bytes_of(&comp));

        run_fs(encoder, &self.ping_view, &self.bright_pipe, &self.bright_bg, "bloom-bright");
        for _ in 0..2 {
            run_fs(encoder, &self.pong_view, &self.blur_pipe, &self.blur_h_bg, "bloom-blur-h");
            run_fs(encoder, &self.ping_view, &self.blur_pipe, &self.blur_v_bg, "bloom-blur-v");
        }
        run_fs(encoder, target_view, &self.comp_pipe, &self.comp_bg, "bloom-comp");
    }
}

fn run_fs(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
    label: &str,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.draw(0..3, 0..1);
}

fn make_buf<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as wgpu::BufferAddress,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn make_src_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    tex: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-bloom-src-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(tex),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn make_comp_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buf: &wgpu::Buffer,
    scene: &wgpu::TextureView,
    bloom: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lemma-bloom-comp-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(scene),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(bloom),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn make_pipe(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    wgsl: &str,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(wgsl)),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[bgl],
        push_constant_ranges: &[],
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_fullscreen"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}
