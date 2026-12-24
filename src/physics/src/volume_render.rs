//! GPU volume rendering of continuous scalar fields (wgpu).
//!
//! Замена трёх плоских ортогональных сечений: поле загружается в 3D-текстуру
//! (`TextureDimension::D3`, `R16Float`, либо `R32Float` при поддержке
//! `FLOAT32_FILTERABLE`), а отрисовка выполняется полным объёмным ray
//! marching'ом (WGSL: `shaders/volume_field.wgsl`) с аналитической палитрой
//! Turbo, передаточной функцией «значение + градиент», front-to-back
//! композитингом и градиентными изоповерхностями (Blinn-Phong + Френель).
//!
//! Рендерер интегрируется в любой render pass:
//! `update_uniforms(queue, uniforms)` → `paint(&mut render_pass)`.

use std::sync::{Arc, Mutex};

use wgpu::{
    BindGroup, BindGroupLayout, BlendState, Buffer, BufferDescriptor, BufferUsages, ColorTargetState,
    ColorWrites, Device, Features, FragmentState, MultisampleState, PipelineLayoutDescriptor,
    PrimitiveState, PrimitiveTopology, Queue, RenderPass, RenderPipeline, RenderPipelineDescriptor,
    Sampler, SamplerDescriptor, ShaderSource, Texture, TextureAspect, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages, TextureView, TextureViewDimension, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexState, VertexStepMode,
};

/// Размер uniform-буфера `Uniforms` в WGSL (байты).
pub const UNIFORM_SIZE: u64 = 272;

/// Режим объёмной визуализации.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolumeMode {
    /// Непрерывный объём (emission–absorption ray marching).
    Volume,
    /// Только гладкие изоповерхности по градиенту поля.
    Isosurfaces,
    /// Объём + изоповерхности одновременно.
    Combined,
}

impl VolumeMode {
    #[inline]
    pub fn as_u32(self) -> u32 {
        match self {
            VolumeMode::Volume => 0,
            VolumeMode::Isosurfaces => 1,
            VolumeMode::Combined => 2,
        }
    }
}

/// Uniform-параметры объёмного рендера (layout — см. WGSL `struct Uniforms`).
///
/// Матрицы хранятся column-major: `m[col * 4 + row]` (стандарт WGSL/wgpu).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct VolumeUniforms {
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub cam_pos: [f32; 4],
    pub aabb_min: [f32; 4],
    pub aabb_max: [f32; 4],
    /// (min_val, max_val, opacity_scale, threshold)
    pub value_range: [f32; 4],
    /// (mode, max_steps, iso_level_count, jitter_seed)
    pub params: [f32; 4],
    /// (grad_scale, dims.x, dims.y, dims.z)
    pub grid_grad: [f32; 4],
    /// (width_px, height_px, 0, 0)
    pub viewport: [f32; 4],
    /// Уровни изоповерхностей (нормированные значения поля, до 8 штук).
    pub iso_levels_a: [f32; 4],
    pub iso_levels_b: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<VolumeUniforms>() as u64 == UNIFORM_SIZE);

impl VolumeUniforms {
    /// Байтовое представление для `Queue::write_buffer` (все поля — POD f32).
    pub fn as_bytes(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(self as *const Self as *const u8, UNIFORM_SIZE as usize)
        }
    }

    /// Уровни изоповерхностей: `levels.len() <= 8`.
    pub fn set_iso_levels(&mut self, levels: &[f32]) {
        self.iso_levels_a = [0.0; 4];
        self.iso_levels_b = [0.0; 4];
        for (i, &lv) in levels.iter().take(8).enumerate() {
            if i < 4 {
                self.iso_levels_a[i] = lv;
            } else {
                self.iso_levels_b[i - 4] = lv;
            }
        }
        self.params[2] = levels.len().min(8) as f32;
    }
}

// ---------------------------------------------------------------------------
// Минимальная матричная математика (column-major, без внешних зависимостей).
// ---------------------------------------------------------------------------

pub type Mat4 = [f32; 16];

pub fn mat4_identity() -> Mat4 {
    let mut m = [0.0f32; 16];
    m[0] = 1.0;
    m[5] = 1.0;
    m[10] = 1.0;
    m[15] = 1.0;
    m
}

pub fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut c = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut acc = 0.0;
            for k in 0..4 {
                acc += a[k * 4 + row] * b[col * 4 + k];
            }
            c[col * 4 + row] = acc;
        }
    }
    c
}

/// Обращение матрицы 4×4 методом Гаусса–Жордана с выбором ведущего элемента.
/// Вход и выход — row-major массивы.
fn invert_row_major(m: &Mat4) -> Option<Mat4> {
    let mut a = *m;
    let mut inv = mat4_identity();
    for col in 0..4 {
        // Выбор ведущего элемента среди ещё не приведённых строк col..4:
        // поиск по всем строкам разрушил бы уже готовые диагональные единицы.
        let mut pivot = col;
        let mut best = a[col * 4 + col].abs();
        for r in col..4 {
            let v = a[r * 4 + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < 1.0e-10 {
            return None;
        }
        if pivot != col {
            for k in 0..4 {
                a.swap(col * 4 + k, pivot * 4 + k);
                inv.swap(col * 4 + k, pivot * 4 + k);
            }
        }
        let scale = 1.0 / a[col * 4 + col];
        for k in 0..4 {
            a[col * 4 + k] *= scale;
            inv[col * 4 + k] *= scale;
        }
        for row in 0..4 {
            if row == col {
                continue;
            }
            let factor = a[row * 4 + col];
            if factor == 0.0 {
                continue;
            }
            for k in 0..4 {
                a[row * 4 + k] -= factor * a[col * 4 + k];
                inv[row * 4 + k] -= factor * inv[col * 4 + k];
            }
        }
    }
    Some(inv)
}

/// Инверсия матрицы в column-major хранении.
pub fn mat4_inverse_column_major(m: &Mat4) -> Option<Mat4> {
    // Вход — column-major M, то есть row-major Mᵀ. Инверсия даёт
    // row-major (Mᵀ)⁻¹ = row-major (M⁻¹)ᵀ, что и есть column-major M⁻¹.
    invert_row_major(m)
}

/// Perspective-проекция в конвенции wgpu (NDC z ∈ [0, 1]).
pub fn perspective_zo(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / fov_y_rad.tan();
    let mut m = [0.0f32; 16];
    m[0] = f / aspect.max(1.0e-4);
    m[5] = f;
    m[10] = far / (near - far);
    m[11] = -1.0;
    m[14] = near * far / (near - far);
    m
}

/// Right-handed look-at (камера смотрит вдоль −Z).
pub fn look_at(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> Mat4 {
    let sub = [center[0] - eye[0], center[1] - eye[1], center[2] - eye[2]];
    let fwd = normalize3(sub);
    let s = normalize3(cross3(fwd, up));
    let u = cross3(s, fwd);
    let mut m = [0.0f32; 16];
    m[0] = s[0];
    m[1] = u[0];
    m[2] = -fwd[0];
    m[4] = s[1];
    m[5] = u[1];
    m[6] = -fwd[1];
    m[8] = s[2];
    m[9] = u[2];
    m[10] = -fwd[2];
    m[12] = -dot3(s, eye);
    m[13] = -dot3(u, eye);
    m[14] = dot3(fwd, eye);
    m[15] = 1.0;
    m
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1.0e-9);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Орбитальная камера вокруг центра AABB прибора (Z — вверх, ось стека слоёв).
/// Возвращает `(eye, view_proj, inv_view_proj)`.
pub fn orbit_camera(
    center: [f32; 3],
    radius: f32,
    yaw_deg: f32,
    pitch_deg: f32,
    aspect: f32,
    fov_deg: f32,
    zoom: f32,
) -> ([f32; 3], Mat4, Mat4) {
    let fov = fov_deg.to_radians();
    let yaw = yaw_deg.to_radians();
    let pitch = pitch_deg.to_radians().clamp(-1.45, 1.45);
    let dist = (radius.max(1.0e-3) * 2.4) / zoom.max(1.0e-3);
    let dir_to_cam = [
        pitch.cos() * yaw.sin(),
        -pitch.cos() * yaw.cos(),
        pitch.sin(),
    ];
    let eye = [
        center[0] + dir_to_cam[0] * dist,
        center[1] + dir_to_cam[1] * dist,
        center[2] + dir_to_cam[2] * dist,
    ];
    let view = look_at(eye, center, [0.0, 0.0, 1.0]);
    let near = (dist - radius * 2.0).max(dist * 0.02);
    let far = (dist * 4.0 + radius * 4.0).max(near + 1.0e-3);
    let proj = perspective_zo(fov, aspect, near, far);
    let view_proj = mat4_mul(&proj, &view);
    let inv = mat4_inverse_column_major(&view_proj).unwrap_or_else(mat4_identity);
    (eye, view_proj, inv)
}

/// Упаковка f32 в биты IEEE 754 half (f16) для 3D-текстуры R16Float.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        return sign | ((m >> shift) as u16);
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

/// Вершины unit-куба [0,1]³ (36 вершин, TriangleList) для bounding box.
pub fn unit_cube_vertices() -> Vec<f32> {
    const CORNERS: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    const FACES: [[usize; 4]; 6] = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    let mut out = Vec::with_capacity(36 * 3);
    for face in FACES {
        for &i in &[face[0], face[1], face[2], face[0], face[2], face[3]] {
            out.extend_from_slice(&CORNERS[i]);
        }
    }
    out
}

const VOLUME_SHADER_WGSL: &str = include_str!("../shaders/volume_field.wgsl");

/// Загруженное поле: текстура, view и bind group (хранятся в Arc, чтобы
/// paint callback мог легально передать их в render pass c lifetime 'rp).
struct FieldBinding {
    _texture: Texture,
    _view: TextureView,
    bind_group: Arc<BindGroup>,
    dims: [u32; 3],
}

/// GPU-рендерер объёмного поля: 3D-текстура, трилинейный сэмплер,
/// uniform-буфер, bind group и render pipeline объёмного ray marching'а.
///
/// Все методы принимают `&self` (внутренняя мутабельность через Mutex),
/// поэтому рендерер живёт в `Arc` и разделяется между UI и paint callback.
pub struct VolumeFieldRenderer {
    pipeline: RenderPipeline,
    bind_group_layout: BindGroupLayout,
    uniform_buf: Buffer,
    bbox_vbuf: Buffer,
    sampler: Sampler,
    dummy_depth_view: TextureView,
    field: Mutex<Option<FieldBinding>>,
    /// `true`, если адаптер поддерживает фильтруемый R32Float.
    pub float32_filterable: bool,
    /// Формат 3D-текстуры поля (R16Float или R32Float).
    pub field_format: TextureFormat,
}

impl VolumeFieldRenderer {
    /// Создание пайплайна под формат цели рендеринга.
    ///
    /// `depth_format` — формат depth attachment существующего render pass
    /// (`None`, если у pass'а нет depth attachment, например pass egui).
    pub fn new(
        device: &Device,
        queue: &Queue,
        color_format: TextureFormat,
        depth_format: Option<TextureFormat>,
    ) -> Self {
        let float32_filterable = device.features().contains(Features::FLOAT32_FILTERABLE);
        let field_format = if float32_filterable {
            TextureFormat::R32Float
        } else {
            TextureFormat::R16Float
        };

        let bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("volume_field_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: wgpu::BufferSize::new(UNIFORM_SIZE),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: TextureViewDimension::D3,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("volume_field_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("volume_field.wgsl"),
            source: ShaderSource::Wgsl(VOLUME_SHADER_WGSL.into()),
        });

        let cube = unit_cube_vertices();
        let bbox_vbuf = device.create_buffer(&BufferDescriptor {
            label: Some("volume_field_bbox_vbuf"),
            size: (cube.len() * std::mem::size_of::<f32>()) as u64,
            usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &bbox_vbuf,
            0,
            unsafe {
                std::slice::from_raw_parts(
                    cube.as_ptr().cast(),
                    cube.len() * std::mem::size_of::<f32>(),
                )
            },
        );

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("volume_field_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &module,
                entry_point: "vs_main",
                buffers: &[VertexBufferLayout {
                    array_stride: 12,
                    step_mode: VertexStepMode::Vertex,
                    attributes: &[VertexAttribute {
                        format: VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    }],
                }],
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: "fs_main",
                targets: &[Some(ColorTargetState {
                    format: color_format,
                    // Шейдер пишет premultiplied alpha (rgb уже умножен на a).
                    blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            // Depth attachment опционален: Some(format) — интеграция в pass с
            // depth-буфером (depth-тест относительно слоёв прибора), None —
            // pass egui без depth attachment.
            depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
                format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: MultisampleState::default(),
            multiview: None,
        });

        let uniform_buf = device.create_buffer(&BufferDescriptor {
            label: Some("volume_field_uniforms"),
            size: UNIFORM_SIZE,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Трилинейный сэмплер с ClampToEdge — аппаратная интерполяция поля.
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("volume_field_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Заглушка depth-текстуры (1×1, значение 1.0): клип по непрозрачной
        // геометрии отключён, пока вызывающий не привяжет реальный pre-pass.
        let dummy_depth = device.create_texture(&TextureDescriptor {
            label: Some("volume_field_dummy_depth"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth24Plus,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth_view = dummy_depth.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let _clear = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("volume_field_dummy_depth_clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dummy_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }
        queue.submit([encoder.finish()]);

        Self {
            pipeline,
            bind_group_layout,
            uniform_buf,
            bbox_vbuf,
            sampler,
            dummy_depth_view,
            field: Mutex::new(None),
            float32_filterable,
            field_format,
        }
    }


    /// Загрузка скалярного поля в 3D-текстуру (пересоздаёт bind group).
    ///
    /// `values` — узлы сетки в x-мажорном порядке: idx = (x·ny + y)·nz + z.
    pub fn upload_field(&self, device: &Device, queue: &Queue, dims: [u32; 3], values: &[f32]) {
        let expected = (dims[0] * dims[1] * dims[2]) as usize;
        assert_eq!(
            values.len(),
            expected,
            "volume values.len() = {}, expected {expected}",
            values.len()
        );

        let size = wgpu::Extent3d {
            width: dims[0],
            height: dims[1],
            depth_or_array_layers: dims[2],
        };
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("volume_field_3d"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D3,
            format: self.field_format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &packed_field_bytes(values, self.field_format),
            wgpu::ImageDataLayout {
                offset: 0,
                // 3D-текстура, плотно упакованные данные — strides не нужны.
                bytes_per_row: None,
                rows_per_image: None,
            },
            size,
        );
        let view = texture.create_view(&Default::default());

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume_field_bind_group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_depth_view),
                },
            ],
        });

        *self.field.lock().unwrap() = Some(FieldBinding {
            _texture: texture,
            _view: view,
            bind_group: Arc::new(bind_group),
            dims,
        });
    }

    /// Измерения загруженной сетки.
    pub fn dims(&self) -> [u32; 3] {
        self.field
            .lock()
            .unwrap()
            .as_ref()
            .map(|b| b.dims)
            .unwrap_or([0, 0, 0])
    }

    /// Текущий bind group (клонируется дёшево — Arc внутри).
    pub fn bind_group(&self) -> Option<Arc<BindGroup>> {
        self.field
            .lock()
            .unwrap()
            .as_ref()
            .map(|b| b.bind_group.clone())
    }

    /// Обновление uniform-параметров (матрицы, диапазон, режим, уровни).
    pub fn update_uniforms(&self, queue: &Queue, uniforms: &VolumeUniforms) {
        queue.write_buffer(&self.uniform_buf, 0, uniforms.as_bytes());
    }

    /// Привязка depth-буфера непрозрачной геометрии (opaque pre-pass) для
    /// корректного depth-тестирования объёма относительно слоёв прибора.
    pub fn set_scene_depth(&self, device: &Device, depth_view: &TextureView) {
        let mut field = self.field.lock().unwrap();
        let Some(binding) = field.as_ref() else {
            return;
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume_field_bind_group_depth"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&binding._view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
            ],
        });
        if let Some(binding) = field.as_mut() {
            binding.bind_group = Arc::new(bind_group);
        }
    }

    /// Отрисовка объёма в текущий render pass.
    ///
    /// `bind_group` — дескриптор из [`Self::bind_group`]; он должен жить
    /// дольше pass'а (хранится в paint callback'е), как требует wgpu.
    pub fn paint<'rp>(&'rp self, pass: &mut RenderPass<'rp>, bind_group: &'rp BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.set_vertex_buffer(0, self.bbox_vbuf.slice(..));
        pass.draw(0..36, 0..1);
    }
}

#[inline]
fn packed_field_bytes(values: &[f32], format: TextureFormat) -> Vec<u8> {
    match format {
        TextureFormat::R32Float => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        _ => values
            .iter()
            .flat_map(|v| f32_to_f16(*v).to_le_bytes())
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16_to_f32(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = ((h >> 10) & 0x1F) as i32;
        let mant = f32::from(h & 0x3FF);
        if exp == 0 {
            return sign * mant * (2.0f32).powi(-24);
        }
        sign * (1.0 + mant / 1024.0) * (2.0f32).powi(exp - 15)
    }

    #[test]
    fn f16_conversions() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3C00);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(-2.0), 0xC000);
        assert_eq!(f32_to_f16(6.0), 0x4600);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16(-f32::INFINITY), 0xFC00);
        assert_eq!(f32_to_f16(f32::NAN) & 0x7C00, 0x7C00);
        // Круговое преобразование с точностью шага half.
        let v = 0.123f32;
        let back = f16_to_f32(f32_to_f16(v));
        assert!((v - back).abs() < 1.0e-3);
    }

    #[test]
    fn uniforms_layout_is_272_bytes() {
        assert_eq!(std::mem::size_of::<VolumeUniforms>() as u64, UNIFORM_SIZE);
        let mut u = VolumeUniforms {
            view_proj: mat4_identity(),
            inv_view_proj: mat4_identity(),
            cam_pos: [0.0; 4],
            aabb_min: [0.0; 4],
            aabb_max: [1.0; 4],
            value_range: [0.0, 1.0, 1.0, 0.3],
            params: [2.0, 256.0, 0.0, 0.5],
            grid_grad: [4.0, 17.0, 7.0, 17.0],
            viewport: [800.0, 600.0, 0.0, 0.0],
            iso_levels_a: [0.0; 4],
            iso_levels_b: [0.0; 4],
        };
        assert_eq!(u.as_bytes().len(), UNIFORM_SIZE as usize);
        u.set_iso_levels(&[0.2, 0.4, 0.6, 0.8, 0.95]);
        assert_eq!(u.iso_levels_a, [0.2, 0.4, 0.6, 0.8]);
        assert_eq!(u.iso_levels_b, [0.95, 0.0, 0.0, 0.0]);
        assert_eq!(u.params[2], 5.0);
    }

    #[test]
    fn inverse_matrix_roundtrips() {
        let view = look_at([2.0, -3.0, 1.5], [0.1, 0.2, 0.3], [0.0, 0.0, 1.0]);
        let proj = perspective_zo(50f32.to_radians(), 1.6, 0.1, 50.0);
        let vp = mat4_mul(&proj, &view);
        let inv = mat4_inverse_column_major(&vp).expect("invertible");
        let product = mat4_mul(&vp, &inv);
        for (i, expected) in mat4_identity().iter().enumerate() {
            assert!((product[i] - expected).abs() < 1.0e-4, "m[{i}] = {}", product[i]);
        }
        // Вырожденная матрица не обращается.
        assert!(mat4_inverse_column_major(&[0.0; 16]).is_none());
    }

    #[test]
    fn orbit_camera_centers_the_device() {
        let center = [0.0, 0.0, 0.0];
        let (eye, view_proj, inv) = orbit_camera(center, 1.0, -35.0, 28.0, 1.5, 45.0, 1.0);
        // Камера сверху по Z (pitch > 0).
        assert!(eye[2] > 0.0);
        // Центр AABB проецируется в центр экрана (x ≈ y ≈ 0), z — в NDC [0,1].
        let clip = mat4_vec4(&view_proj, [0.0, 0.0, 0.0, 1.0]);
        assert!(clip[3] > 0.0);
        let ndc = [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]];
        assert!(ndc[0].abs() < 1.0e-4 && ndc[1].abs() < 1.0e-4);
        assert!((0.0..=1.0).contains(&ndc[2]));
        // Обратная матрица восстанавливает мировую точку из NDC.
        let world = mat4_vec4(&inv, [0.0, 0.0, ndc[2], 1.0]);
        let world = [world[0] / world[3], world[1] / world[3], world[2] / world[3]];
        assert!(std::iter::zip(world, center).all(|(a, b)| (a - b).abs() < 1.0e-3));
    }

    fn mat4_vec4(m: &Mat4, v: [f32; 4]) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for (r, o) in out.iter_mut().enumerate() {
            *o = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3];
        }
        out
    }

    #[test]
    fn unit_cube_has_36_vertices_within_bounds() {
        let verts = unit_cube_vertices();
        assert_eq!(verts.len(), 36 * 3);
        assert!(verts.iter().all(|v| (0.0..=1.0).contains(v)));
    }

    /// WGSL-шейдер обязан разбираться и проходить валидацию naga
    /// ( тот же фронтенд, что использует wgpu при create_shader_module ).
    #[test]
    fn volume_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(VOLUME_SHADER_WGSL)
            .expect("volume_field.wgsl: parse error");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .expect("volume_field.wgsl: validation error");
    }
}
