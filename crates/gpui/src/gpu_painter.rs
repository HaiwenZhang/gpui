//! Native GPU painter integration ordered alongside ordinary GPUI primitives.
//!
//! Applications implement [`GpuPainter`], register it on a [`Window`] with
//! [`Window::register_gpu_painter`], and draw immutable snapshots using the
//! [`gpu_surface`] element (or directly during paint via [`Window::paint_gpu`]).
//! Native backend contexts are provided by the respective renderer crates
//! (`gpui_renderer_d3d11`, `gpui_renderer_wgpu`, `gpui_platform_apple`) through
//! [`NativeGpuContextFamily`] and [`NativeGpuPassContextFamily`], keeping `gpui`
//! free of graphics SDK dependencies.

use crate::{
    AnyWindowHandle, App, Bounds, ContentMask, DrawOrder, Element, ElementId, GlobalElementId,
    InspectorElementId, LayoutId, Pixels, ScaledPixels, Style, StyleRefinement, Styled, Window,
    point, size,
};
use anyhow::Result;
use gpui_util::ResultExt;
use refineable::Refineable as _;
use std::{
    any::{Any, TypeId},
    cell::RefCell,
    fmt,
    marker::PhantomData,
    ptr::NonNull,
    rc::{Rc, Weak},
    sync::Arc,
};

/// Associates a `'static` tag type with a lifetime-parameterized native GPU
/// preparation or independent-paint context.
///
/// Renderer crates implement this trait for their backend context types so
/// applications can borrow native handles from [`GpuPrepareContext`] and
/// [`GpuPaintContext`] without `gpui` depending on backend SDK crates.
pub trait NativeGpuContextFamily: 'static {
    /// The concrete backend context type parameterized by the frame borrow `'a`.
    type Context<'a>;
}

/// Associates a `'static` tag type with a native shared-pass context
/// parameterized by the callback borrow `'a` and render-pass lifetime `'pass`.
pub trait NativeGpuPassContextFamily: 'static {
    /// The concrete backend shared-pass context type.
    type Context<'a, 'pass>
    where
        'pass: 'a;
}

/// Native GPU resources borrowed before ordinary scene drawing begins.
///
/// Use application-owned targets for offscreen work (such as CAD depth/MSAA
/// viewports or compute passes). Do not submit or present the frame, retain
/// borrowed frame resources, reenter GPUI, or leave an application encoder
/// active on return.
pub struct GpuPrepareContext<'a> {
    target: GpuPaintTarget,
    backend: GpuBackend,
    type_id: TypeId,
    raw: NonNull<()>,
    // Invariant in `'a` so the borrowed native context lifetime cannot be
    // widened or narrowed across `downcast_mut`.
    _marker: PhantomData<fn(&'a ()) -> &'a ()>,
}

impl<'a> GpuPrepareContext<'a> {
    /// Invokes `f` with a scoped [`GpuPrepareContext`] wrapping `native`.
    #[doc(hidden)]
    pub fn with_native<F: NativeGpuContextFamily, R>(
        target: GpuPaintTarget,
        backend: GpuBackend,
        native: &'a mut F::Context<'a>,
        f: impl FnOnce(&mut GpuPrepareContext<'a>) -> R,
    ) -> R {
        let mut context = Self {
            target,
            backend,
            type_id: TypeId::of::<F>(),
            raw: NonNull::from(native).cast::<()>(),
            _marker: PhantomData,
        };
        f(&mut context)
    }

    /// Geometry and opacity for the surface being prepared.
    pub fn target(&self) -> GpuPaintTarget {
        self.target
    }

    /// The active native graphics backend.
    pub fn backend(&self) -> GpuBackend {
        self.backend
    }

    /// Drawing capabilities provided by the active backend.
    pub fn capabilities(&self) -> GpuCapabilities {
        self.backend.capabilities()
    }

    /// Borrows the concrete backend context if it matches `F`.
    pub fn downcast_ref<F: NativeGpuContextFamily>(&self) -> Option<&F::Context<'a>> {
        if self.type_id == TypeId::of::<F>() {
            // SAFETY: `self.type_id` matches `F`, which guarantees `self.raw` was
            // created from a live `&'a mut F::Context<'a>` in `with_native` whose
            // borrow outlives `&self`, and `GpuPrepareContext<'a>` is invariant in `'a`.
            Some(unsafe { self.raw.cast::<F::Context<'a>>().as_ref() })
        } else {
            None
        }
    }

    /// Mutably borrows the concrete backend context if it matches `F`.
    pub fn downcast_mut<F: NativeGpuContextFamily>(&mut self) -> Option<&mut F::Context<'a>> {
        if self.type_id == TypeId::of::<F>() {
            // SAFETY: `self.type_id` matches `F`, which guarantees `self.raw` was
            // created from a live `&'a mut F::Context<'a>` in `with_native`.
            // Exclusive access is upheld by `&mut self`, and `'a` is invariant.
            Some(unsafe { self.raw.cast::<F::Context<'a>>().as_mut() })
        } else {
            None
        }
    }
}

/// Access to GPUI's active render pass when [`GpuDrawMode::SharedPass`] is used.
///
/// GPUI sets the viewport to the full surface bounds and clips writes to an
/// integer scissor rect inside `target.clip`. Preserve existing color, match
/// the color format and sample count, apply `target.opacity`, never write to
/// GPUI's depth attachment, and leave the pass open without replacing
/// attachments.
pub struct GpuPassContext<'a, 'pass: 'a> {
    target: GpuPaintTarget,
    backend: GpuBackend,
    type_id: TypeId,
    raw: NonNull<()>,
    // Invariant in both `'a` and `'pass`.
    _marker: PhantomData<fn(&'a (), &'pass ()) -> (&'a (), &'pass ())>,
}

impl<'a, 'pass: 'a> GpuPassContext<'a, 'pass> {
    /// Invokes `f` with a scoped [`GpuPassContext`] wrapping `native`.
    #[doc(hidden)]
    pub fn with_native<F: NativeGpuPassContextFamily, R>(
        target: GpuPaintTarget,
        backend: GpuBackend,
        native: &'a mut F::Context<'a, 'pass>,
        f: impl FnOnce(&mut GpuPassContext<'a, 'pass>) -> R,
    ) -> R {
        let mut context = Self {
            target,
            backend,
            type_id: TypeId::of::<F>(),
            raw: NonNull::from(native).cast::<()>(),
            _marker: PhantomData,
        };
        f(&mut context)
    }

    /// Geometry and inherited opacity for the surface being drawn.
    pub fn target(&self) -> GpuPaintTarget {
        self.target
    }

    /// The active native graphics backend.
    pub fn backend(&self) -> GpuBackend {
        self.backend
    }

    /// Drawing capabilities provided by the active backend.
    pub fn capabilities(&self) -> GpuCapabilities {
        self.backend.capabilities()
    }

    /// Borrows the concrete backend pass context if it matches `F`.
    pub fn downcast_ref<F: NativeGpuPassContextFamily>(&self) -> Option<&F::Context<'a, 'pass>> {
        if self.type_id == TypeId::of::<F>() {
            // SAFETY: `self.type_id` matches `F`, guaranteeing `self.raw` points
            // to a live `F::Context<'a, 'pass>` created in `with_native`, and
            // `GpuPassContext<'a, 'pass>` is invariant in both lifetimes.
            Some(unsafe { self.raw.cast::<F::Context<'a, 'pass>>().as_ref() })
        } else {
            None
        }
    }

    /// Mutably borrows the concrete backend pass context if it matches `F`.
    pub fn downcast_mut<F: NativeGpuPassContextFamily>(
        &mut self,
    ) -> Option<&mut F::Context<'a, 'pass>> {
        if self.type_id == TypeId::of::<F>() {
            // SAFETY: `self.type_id` matches `F`, guaranteeing `self.raw` points
            // to a live `F::Context<'a, 'pass>` created in `with_native`.
            // Exclusive access is upheld by `&mut self`, and both lifetimes are
            // invariant.
            Some(unsafe { self.raw.cast::<F::Context<'a, 'pass>>().as_mut() })
        } else {
            None
        }
    }
}

/// Independent drawing access at the surface's position in the scene when
/// [`GpuDrawMode::OwnPass`] is used.
///
/// Preserve existing color target contents (use `Load`/`Store`), clip writes to
/// `target.clip`, apply `target.opacity`, and end any application-created
/// encoders before returning.
pub struct GpuPaintContext<'a> {
    target: GpuPaintTarget,
    backend: GpuBackend,
    type_id: TypeId,
    raw: NonNull<()>,
    // Invariant in `'a`.
    _marker: PhantomData<fn(&'a ()) -> &'a ()>,
}

impl<'a> GpuPaintContext<'a> {
    /// Invokes `f` with a scoped [`GpuPaintContext`] wrapping `native`.
    #[doc(hidden)]
    pub fn with_native<F: NativeGpuContextFamily, R>(
        target: GpuPaintTarget,
        backend: GpuBackend,
        native: &'a mut F::Context<'a>,
        f: impl FnOnce(&mut GpuPaintContext<'a>) -> R,
    ) -> R {
        let mut context = Self {
            target,
            backend,
            type_id: TypeId::of::<F>(),
            raw: NonNull::from(native).cast::<()>(),
            _marker: PhantomData,
        };
        f(&mut context)
    }

    /// Geometry and inherited opacity for the surface being drawn.
    pub fn target(&self) -> GpuPaintTarget {
        self.target
    }

    /// The active native graphics backend.
    pub fn backend(&self) -> GpuBackend {
        self.backend
    }

    /// Drawing capabilities provided by the active backend.
    pub fn capabilities(&self) -> GpuCapabilities {
        self.backend.capabilities()
    }

    /// Borrows the concrete backend paint context if it matches `F`.
    pub fn downcast_ref<F: NativeGpuContextFamily>(&self) -> Option<&F::Context<'a>> {
        if self.type_id == TypeId::of::<F>() {
            // SAFETY: `self.type_id` matches `F`, guaranteeing `self.raw` points
            // to a live `F::Context<'a>` created in `with_native`, and `'a` is
            // invariant.
            Some(unsafe { self.raw.cast::<F::Context<'a>>().as_ref() })
        } else {
            None
        }
    }

    /// Mutably borrows the concrete backend paint context if it matches `F`.
    pub fn downcast_mut<F: NativeGpuContextFamily>(&mut self) -> Option<&mut F::Context<'a>> {
        if self.type_id == TypeId::of::<F>() {
            // SAFETY: `self.type_id` matches `F`, guaranteeing `self.raw` points
            // to a live `F::Context<'a>` created in `with_native`. Exclusive
            // access is upheld by `&mut self`, and `'a` is invariant.
            Some(unsafe { self.raw.cast::<F::Context<'a>>().as_mut() })
        } else {
            None
        }
    }
}

/// Application GPU drawing registered with [`Window::register_gpu_painter`].
///
/// Painters live on GPUI's foreground thread alongside the window that owns
/// them, so native backend handles (such as `objc2-metal` objects on macOS or
/// `wgpu` pipelines on WebAssembly) can be stored directly without `Send`
/// wrappers. Callbacks execute serially and must not reenter GPUI, submit or
/// present the frame, retain borrowed frame resources, or run a nested OS
/// event loop (such as a modal dialog or a COM call that pumps messages):
/// they run while the window's renderer is borrowed.
///
/// GPU validation errors raised by commands a painter encodes into GPUI's
/// frame can invalidate the whole frame on some backends, so match the
/// documented formats, sample counts, and state contracts exactly.
pub trait GpuPainter: 'static {
    /// Immutable application data retained by scenes, including cached scene
    /// replays.
    type Snapshot: 'static;

    /// Returns whether this painter supports the window's native backend.
    fn supports_backend(&self, backend: GpuBackend) -> bool;

    /// Prepares one visible surface before ordinary scene drawing begins.
    ///
    /// Typical uses include uploading vertex/uniform buffers, running compute
    /// shaders, or rendering an offscreen MSAA + depth viewport. Returning an
    /// error skips this surface's remaining stages for the current frame.
    fn prepare(
        &mut self,
        _context: &mut GpuPrepareContext<'_>,
        _snapshot: &Self::Snapshot,
    ) -> Result<()> {
        Ok(())
    }

    /// Runs after all visible surfaces in the scene have completed [`Self::prepare`],
    /// once per successfully prepared surface, before ordinary UI drawing begins.
    fn finish_prepare(
        &mut self,
        _context: &mut GpuPrepareContext<'_>,
        _snapshot: &Self::Snapshot,
    ) -> Result<()> {
        Ok(())
    }

    /// Selects how this surface should be drawn after preparation completes.
    ///
    /// Choosing a mode unsupported by `capabilities` skips drawing and records
    /// an error on [`GpuPainterHandle::status`] instead of silently falling back.
    fn draw_mode(&self, _capabilities: GpuCapabilities, _snapshot: &Self::Snapshot) -> GpuDrawMode {
        GpuDrawMode::OwnPass
    }

    /// Draws into GPUI's current render pass when [`GpuDrawMode::SharedPass`] is
    /// selected.
    fn draw_in_pass(
        &mut self,
        _context: &mut GpuPassContext<'_, '_>,
        _snapshot: &Self::Snapshot,
    ) -> Result<()> {
        anyhow::bail!("Shared-pass drawing is not implemented by this painter")
    }

    /// Encodes independent drawing at this surface's position in the scene when
    /// [`GpuDrawMode::OwnPass`] is selected.
    fn paint(
        &mut self,
        _context: &mut GpuPaintContext<'_>,
        _snapshot: &Self::Snapshot,
    ) -> Result<()> {
        anyhow::bail!("Independent drawing is not implemented by this painter")
    }

    /// Releases GPU resources before the device or window renderer is retired.
    ///
    /// Window resize alone does not call `reset`. After
    /// [`GpuResetReason::DeviceReplaced`], recreate resources on the device
    /// supplied by the next callback.
    fn reset(&mut self, reason: GpuResetReason);
}

/// The native graphics API used by a window's renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuBackend {
    /// Apple's Metal renderer (`gpui_platform_apple`).
    Metal,
    /// The wgpu renderer (`gpui_renderer_wgpu`), regardless of its internal API.
    Wgpu,
    /// Windows' Direct3D 11 renderer (`gpui_renderer_d3d11`).
    D3D11,
}

impl GpuBackend {
    /// Returns the drawing capabilities exposed by this backend.
    pub fn capabilities(self) -> GpuCapabilities {
        GpuCapabilities { backend: self }
    }
}

/// Drawing access capabilities supported by the current window's renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCapabilities {
    backend: GpuBackend,
}

impl GpuCapabilities {
    /// Returns the active native backend.
    pub fn backend(self) -> GpuBackend {
        self.backend
    }

    /// Returns whether this backend supports the requested [`GpuDrawMode`].
    pub fn supports(self, mode: GpuDrawMode) -> bool {
        mode == GpuDrawMode::OwnPass || self.backend != GpuBackend::D3D11
    }
}

/// How an application GPU painter accesses the window's render target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuDrawMode {
    /// Draw into GPUI's current UI render pass without replacing attachments.
    /// Supported on Metal and wgpu.
    SharedPass,
    /// End GPUI's current pass and let the painter encode independent passes.
    /// Supported on Metal, wgpu, and D3D11.
    #[default]
    OwnPass,
}

/// Reason why a painter must release its GPU resources.
///
/// Not every backend replaces its device: Metal never does, and WebAssembly
/// has no recovery path, so painters there only see
/// [`GpuResetReason::WindowDestroyed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuResetReason {
    /// The window's underlying graphics device was lost or replaced.
    DeviceReplaced,
    /// The owning window renderer is being destroyed.
    WindowDestroyed,
}

/// Geometry and inherited opacity in physical pixels in the current target's
/// coordinate system.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuPaintTarget {
    /// Full color target dimensions in physical pixels `[width, height]`.
    pub size: [u32; 2],
    /// Complete element bounds in physical pixels, even when partially clipped.
    pub bounds: Bounds<ScaledPixels>,
    /// Intersection of `bounds`, inherited content clip, and target edges.
    pub clip: Bounds<ScaledPixels>,
    /// Logical to physical pixel scale factor.
    pub scale_factor: f32,
    /// Sample count of the window color attachment.
    pub sample_count: u32,
    /// Inherited element opacity (`0.0..=1.0`); apply when writing color.
    pub opacity: f32,
}

impl GpuPaintTarget {
    /// Returns an integer scissor rect `[left, top, width, height]` contained
    /// within `self.clip` and `self.size`.
    ///
    /// Fractional edges round inward so writes cannot escape the inherited clip.
    /// A subpixel clip may produce zero width or height.
    pub fn scissor_rect(&self) -> [u32; 4] {
        let left = self.clip.origin.x.0.ceil().clamp(0.0, self.size[0] as f32) as u32;
        let top = self.clip.origin.y.0.ceil().clamp(0.0, self.size[1] as f32) as u32;
        let right = self.clip.right().0.floor().clamp(0.0, self.size[0] as f32) as u32;
        let bottom = self.clip.bottom().0.floor().clamp(0.0, self.size[1] as f32) as u32;
        [
            left,
            top,
            right.saturating_sub(left),
            bottom.saturating_sub(top),
        ]
    }

    /// Returns a viewport covering the part of [`Self::bounds`] inside the
    /// target, plus the clip-space remap that keeps geometry where a viewport
    /// of the full `bounds` would have put it.
    ///
    /// Metal rejects viewports that extend past the render target, which
    /// happens whenever an element is partly scrolled out of the window. Set
    /// [`GpuViewport::rect`] as the viewport and apply the remap to clip-space
    /// positions: `clip.xy = clip.xy * clip_scale + clip_offset * clip.w`.
    /// When `bounds` lies inside the target the remap is the identity.
    ///
    /// Returns `None` when `bounds` doesn't overlap the target.
    pub fn clamped_viewport(&self) -> Option<GpuViewport> {
        let target_bounds = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(
                ScaledPixels(self.size[0] as f32),
                ScaledPixels(self.size[1] as f32),
            ),
        );
        let rect = self.bounds.intersect(&target_bounds);
        let (x0, y0) = (self.bounds.origin.x.0, self.bounds.origin.y.0);
        let (w, h) = (self.bounds.size.width.0, self.bounds.size.height.0);
        let (vx, vy) = (rect.origin.x.0, rect.origin.y.0);
        let (vw, vh) = (rect.size.width.0, rect.size.height.0);
        if !(vw > 0.0 && vh > 0.0) {
            return None;
        }
        Some(GpuViewport {
            rect,
            clip_scale: [w / vw, h / vh],
            clip_offset: [
                (w + 2.0 * (x0 - vx)) / vw - 1.0,
                1.0 - h / vh - 2.0 * (y0 - vy) / vh,
            ],
        })
    }
}

/// A viewport clamped to the render target, from
/// [`GpuPaintTarget::clamped_viewport`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuViewport {
    /// Viewport rectangle in physical pixels, inside the render target.
    pub rect: Bounds<ScaledPixels>,
    /// Per-axis clip-space scale to apply before the viewport transform.
    pub clip_scale: [f32; 2],
    /// Per-axis clip-space offset, multiplied by `clip.w`.
    pub clip_offset: [f32; 2],
}

/// Diagnostic counters and error state for a registered [`GpuPainter`].
///
/// These track CPU-side encoding calls, not asynchronous GPU completion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuPainterStatus {
    /// Number of successful `draw_in_pass` / `paint` callback encodings.
    pub encoded: u64,
    /// Number of [`GpuPainter::reset`] invocations.
    pub resets: u64,
    /// Most recent preparation or drawing error, cleared by the next successful draw.
    pub last_error: Option<String>,
}

/// Type-erased painter callbacks invoked by platform renderers.
#[doc(hidden)]
pub trait ErasedGpuPainter {
    fn supports_backend_erased(&self, backend: GpuBackend) -> bool;
    fn prepare_erased(&mut self, context: &mut GpuPrepareContext<'_>, data: &dyn Any)
    -> Result<()>;
    fn finish_prepare_erased(
        &mut self,
        context: &mut GpuPrepareContext<'_>,
        data: &dyn Any,
    ) -> Result<()>;
    fn draw_mode_erased(
        &self,
        capabilities: GpuCapabilities,
        data: &dyn Any,
    ) -> Result<GpuDrawMode>;
    fn draw_in_pass_erased(
        &mut self,
        context: &mut GpuPassContext<'_, '_>,
        data: &dyn Any,
    ) -> Result<()>;
    fn paint_erased(&mut self, context: &mut GpuPaintContext<'_>, data: &dyn Any) -> Result<()>;
    fn reset_erased(&mut self, reason: GpuResetReason);
}

fn painter_snapshot<P: GpuPainter>(data: &dyn Any) -> Result<&P::Snapshot> {
    data.downcast_ref::<P::Snapshot>()
        .ok_or_else(|| anyhow::anyhow!("GPU painter snapshot has an incompatible type"))
}

impl<P: GpuPainter> ErasedGpuPainter for P {
    fn supports_backend_erased(&self, backend: GpuBackend) -> bool {
        GpuPainter::supports_backend(self, backend)
    }

    fn prepare_erased(
        &mut self,
        context: &mut GpuPrepareContext<'_>,
        data: &dyn Any,
    ) -> Result<()> {
        GpuPainter::prepare(self, context, painter_snapshot::<P>(data)?)
    }

    fn finish_prepare_erased(
        &mut self,
        context: &mut GpuPrepareContext<'_>,
        data: &dyn Any,
    ) -> Result<()> {
        GpuPainter::finish_prepare(self, context, painter_snapshot::<P>(data)?)
    }

    fn draw_mode_erased(
        &self,
        capabilities: GpuCapabilities,
        data: &dyn Any,
    ) -> Result<GpuDrawMode> {
        Ok(GpuPainter::draw_mode(
            self,
            capabilities,
            painter_snapshot::<P>(data)?,
        ))
    }

    fn draw_in_pass_erased(
        &mut self,
        context: &mut GpuPassContext<'_, '_>,
        data: &dyn Any,
    ) -> Result<()> {
        GpuPainter::draw_in_pass(self, context, painter_snapshot::<P>(data)?)
    }

    fn paint_erased(&mut self, context: &mut GpuPaintContext<'_>, data: &dyn Any) -> Result<()> {
        GpuPainter::paint(self, context, painter_snapshot::<P>(data)?)
    }

    fn reset_erased(&mut self, reason: GpuResetReason) {
        GpuPainter::reset(self, reason);
    }
}

struct GpuPainterEntry {
    painter: RefCell<Box<dyn ErasedGpuPainter>>,
    status: RefCell<GpuPainterStatus>,
}

impl GpuPainterEntry {
    fn new(painter: Box<dyn ErasedGpuPainter>) -> Self {
        Self {
            painter: RefCell::new(painter),
            status: RefCell::new(GpuPainterStatus::default()),
        }
    }

    /// Records `error` as the painter's most recent error.
    ///
    /// The error is logged only when it differs from the previous one, so a
    /// painter that fails the same way every frame doesn't flood the log.
    fn record_error(&self, error: &anyhow::Error) {
        let message = format!("{error:#}");
        let mut status = self.status.borrow_mut();
        if status.last_error.as_deref() != Some(message.as_str()) {
            log::error!("GPU painter error: {message}");
            status.last_error = Some(message);
        }
    }

    fn record_encoded(&self) {
        let mut status = self.status.borrow_mut();
        status.encoded += 1;
        status.last_error = None;
    }

    fn record_reset(&self) {
        self.status.borrow_mut().resets += 1;
    }
}

/// Strongly typed, window-scoped handle to a registered [`GpuPainter`].
///
/// Dropping all clones of this handle allows the renderer to prune its weak
/// reference on future registrations or resets.
pub struct GpuPainterHandle<Snapshot: 'static> {
    owner: AnyWindowHandle,
    entry: Rc<GpuPainterEntry>,
    _snapshot: PhantomData<fn() -> Snapshot>,
}

impl<Snapshot: 'static> Clone for GpuPainterHandle<Snapshot> {
    fn clone(&self) -> Self {
        Self {
            owner: self.owner,
            entry: Rc::clone(&self.entry),
            _snapshot: PhantomData,
        }
    }
}

impl<Snapshot: 'static> fmt::Debug for GpuPainterHandle<Snapshot> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuPainterHandle")
            .field("owner", &self.owner)
            .field("status", &self.status())
            .finish()
    }
}

impl<Snapshot: 'static> GpuPainterHandle<Snapshot> {
    pub(crate) fn new<P: GpuPainter<Snapshot = Snapshot>>(
        owner: AnyWindowHandle,
        painter: P,
    ) -> (Self, GpuPainterRegistration) {
        let entry = Rc::new(GpuPainterEntry::new(Box::new(painter)));
        let handle = Self {
            owner,
            entry: Rc::clone(&entry),
            _snapshot: PhantomData,
        };
        let registration = GpuPainterRegistration {
            entry: Rc::downgrade(&entry),
            _keep_alive: entry,
        };
        (handle, registration)
    }

    /// Returns the window handle that owns this painter.
    pub fn owner(&self) -> AnyWindowHandle {
        self.owner
    }

    /// Returns a snapshot of encoding diagnostics and the most recent error.
    pub fn status(&self) -> GpuPainterStatus {
        self.entry.status.borrow().clone()
    }

    /// Creates a [`GpuSurface`] element bound to this painter handle.
    pub fn surface(&self, snapshot: impl Into<Arc<Snapshot>>) -> GpuSurface<Snapshot> {
        gpu_surface(self, snapshot)
    }

    /// Converts this typed handle into a type-erased handle for scene storage.
    #[doc(hidden)]
    pub fn erase(&self) -> AnyGpuPainterHandle {
        AnyGpuPainterHandle {
            entry: Rc::clone(&self.entry),
        }
    }
}

/// Type-erased handle stored inside [`GpuPaintPrimitive`] in a [`crate::Scene`].
#[derive(Clone)]
#[doc(hidden)]
pub struct AnyGpuPainterHandle {
    entry: Rc<GpuPainterEntry>,
}

impl fmt::Debug for AnyGpuPainterHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnyGpuPainterHandle")
            .field("status", &self.entry.status.borrow().clone())
            .finish()
    }
}

impl AnyGpuPainterHandle {
    /// Invokes a preparation callback without incrementing the `encoded` counter.
    ///
    /// Errors are recorded on [`GpuPainterHandle::status`] and logged when
    /// they change, so callers don't need to log them again.
    pub fn invoke_prepare(
        &self,
        f: impl FnOnce(&mut dyn ErasedGpuPainter) -> Result<()>,
    ) -> Result<()> {
        let Ok(mut painter) = self.entry.painter.try_borrow_mut() else {
            let error = anyhow::anyhow!("GPU painter cannot be reentered during a callback");
            self.entry.record_error(&error);
            return Err(error);
        };
        let result = f(painter.as_mut());
        if let Err(error) = &result {
            self.entry.record_error(error);
        }
        result
    }

    /// Queries the painter's drawing mode and validates it against `capabilities`.
    ///
    /// Errors are recorded and logged like [`Self::invoke_prepare`].
    pub fn select_draw_mode(
        &self,
        capabilities: GpuCapabilities,
        data: &dyn Any,
    ) -> Result<GpuDrawMode> {
        let Ok(painter) = self.entry.painter.try_borrow() else {
            let error = anyhow::anyhow!("GPU painter cannot be reentered during mode selection");
            self.entry.record_error(&error);
            return Err(error);
        };
        let mode = match painter.draw_mode_erased(capabilities, data) {
            Ok(mode) => mode,
            Err(error) => {
                self.entry.record_error(&error);
                return Err(error);
            }
        };
        if !capabilities.supports(mode) {
            let error = anyhow::anyhow!(
                "GPU draw mode {mode:?} is not supported by {:?} backend",
                capabilities.backend()
            );
            self.entry.record_error(&error);
            return Err(error);
        }
        Ok(mode)
    }

    /// Invokes a drawing callback (`draw_in_pass` or `paint`) and updates status.
    ///
    /// Errors are recorded and logged like [`Self::invoke_prepare`].
    pub fn invoke(&self, f: impl FnOnce(&mut dyn ErasedGpuPainter) -> Result<()>) -> Result<()> {
        let Ok(mut painter) = self.entry.painter.try_borrow_mut() else {
            let error = anyhow::anyhow!("GPU painter cannot be reentered during a callback");
            self.entry.record_error(&error);
            return Err(error);
        };
        let result = f(painter.as_mut());
        match &result {
            Ok(()) => self.entry.record_encoded(),
            Err(error) => self.entry.record_error(error),
        }
        result
    }

    /// Records an error for this painter without invoking it, for example when
    /// the backend can't draw the surface. Logged like [`Self::invoke_prepare`].
    pub fn record_error(&self, error: anyhow::Error) {
        self.entry.record_error(&error);
    }

    /// Returns a snapshot of encoding diagnostics for this painter.
    pub fn status(&self) -> GpuPainterStatus {
        self.entry.status.borrow().clone()
    }
}

/// Registration payload passed from [`Window::register_gpu_painter`] to a
/// [`crate::PlatformWindow`].
#[doc(hidden)]
pub struct GpuPainterRegistration {
    entry: Weak<GpuPainterEntry>,
    // Retained only until the backend validates and registers the weak handle.
    _keep_alive: Rc<GpuPainterEntry>,
}

impl GpuPainterRegistration {
    /// Checks whether the registered painter declares support for `backend`.
    pub fn validate(&self, backend: GpuBackend) -> Result<()> {
        let supported = self
            ._keep_alive
            .painter
            .borrow()
            .supports_backend_erased(backend);
        anyhow::ensure!(
            supported,
            "GPU painter does not support the {backend:?} backend"
        );
        Ok(())
    }
}

/// Per-renderer registry tracking registered painters so device resets and
/// window destruction notify all live painters.
#[derive(Default)]
#[doc(hidden)]
pub struct GpuPainterRegistry {
    painters: RefCell<Vec<Weak<GpuPainterEntry>>>,
}

impl GpuPainterRegistry {
    /// Records a validated painter registration in this registry.
    pub fn register(&self, registration: GpuPainterRegistration) {
        let mut painters = self.painters.borrow_mut();
        painters.retain(|entry| entry.strong_count() > 0);
        painters.push(registration.entry);
    }

    /// Notifies all live painters of a lifecycle reset and prunes dead handles.
    ///
    /// When `reason` is [`GpuResetReason::WindowDestroyed`], the registry is
    /// drained so calling `destroy()` followed by `Drop` does not notify
    /// painters twice.
    pub fn reset(&self, reason: GpuResetReason) {
        let entries: Vec<Rc<GpuPainterEntry>> = {
            let mut painters = self.painters.borrow_mut();
            if reason == GpuResetReason::WindowDestroyed {
                std::mem::take(&mut *painters)
                    .into_iter()
                    .filter_map(|weak| weak.upgrade())
                    .collect()
            } else {
                let mut live = Vec::with_capacity(painters.len());
                painters.retain(|weak| {
                    if let Some(entry) = weak.upgrade() {
                        live.push(entry);
                        true
                    } else {
                        false
                    }
                });
                live
            }
        };
        for entry in entries {
            if let Ok(mut painter) = entry.painter.try_borrow_mut() {
                painter.reset_erased(reason);
                entry.record_reset();
            } else {
                // Only reachable if a painter callback is on the stack, which
                // renderers never allow while resetting.
                entry.record_error(&anyhow::anyhow!(
                    "GPU painter was borrowed during {reason:?} reset and did not release its resources"
                ));
            }
        }
    }
}

/// Immutable per-paint payload retained in [`GpuPaintSurface`].
#[derive(Clone)]
#[doc(hidden)]
pub struct GpuPaintPrimitive {
    pub handle: AnyGpuPainterHandle,
    pub data: Arc<dyn Any>,
    pub scale_factor: f32,
    pub opacity: f32,
}

impl fmt::Debug for GpuPaintPrimitive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuPaintPrimitive")
            .field("handle", &self.handle)
            .field("scale_factor", &self.scale_factor)
            .field("opacity", &self.opacity)
            .finish()
    }
}

impl GpuPaintPrimitive {
    /// Builds a [`GpuPaintTarget`] for a concrete render target size and sample count.
    pub fn target(
        &self,
        size_px: [u32; 2],
        bounds: Bounds<ScaledPixels>,
        content_mask: ContentMask<ScaledPixels>,
        sample_count: u32,
    ) -> GpuPaintTarget {
        let target_bounds = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(
                ScaledPixels(size_px[0] as f32),
                ScaledPixels(size_px[1] as f32),
            ),
        );
        let clip = bounds
            .intersect(&content_mask.bounds)
            .intersect(&target_bounds);
        GpuPaintTarget {
            size: size_px,
            bounds,
            clip,
            scale_factor: self.scale_factor,
            sample_count,
            opacity: self.opacity,
        }
    }
}

/// Scene primitive representing one native GPU painter draw call.
#[derive(Clone, Debug)]
pub struct GpuPaintSurface {
    /// Draw order assigned by the scene's overlap graph.
    pub order: DrawOrder,
    /// Full snapped bounds in physical pixels.
    pub bounds: Bounds<ScaledPixels>,
    /// Inherited content clip mask in physical pixels.
    pub content_mask: ContentMask<ScaledPixels>,
    /// Painter handle, immutable snapshot, scale factor, and inherited opacity.
    #[doc(hidden)]
    pub draw: GpuPaintPrimitive,
}

/// Declarative GPUI element that draws an immutable `Snapshot` with a
/// registered [`GpuPainterHandle`].
pub struct GpuSurface<Snapshot: 'static> {
    handle: GpuPainterHandle<Snapshot>,
    snapshot: Arc<Snapshot>,
    style: StyleRefinement,
}

/// Creates a [`GpuSurface`] element that renders `snapshot` using `handle` at
/// the element's laid-out bounds, clip mask, and inherited opacity.
pub fn gpu_surface<Snapshot: 'static>(
    handle: &GpuPainterHandle<Snapshot>,
    snapshot: impl Into<Arc<Snapshot>>,
) -> GpuSurface<Snapshot> {
    GpuSurface {
        handle: handle.clone(),
        snapshot: snapshot.into(),
        style: StyleRefinement::default(),
    }
}

impl<Snapshot: 'static> Styled for GpuSurface<Snapshot> {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.style
    }
}

impl<Snapshot: 'static> Element for GpuSurface<Snapshot> {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let mut style = Style::default();
        style.refine(&self.style);
        let layout_id = window.request_layout(style, [], cx);
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _window: &mut Window,
        _cx: &mut App,
    ) -> Self::PrepaintState {
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        _cx: &mut App,
    ) {
        window
            .paint_gpu(bounds, &self.handle, Arc::clone(&self.snapshot))
            .log_err();
    }
}

/// Preparation pass selector for [`prepare_gpu_paints`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum GpuPreparationPhase {
    /// Per-surface preparation pass (`GpuPainter::prepare`).
    Prepare,
    /// Post-preparation pass (`GpuPainter::finish_prepare`).
    FinishPrepare,
}

/// Selected draw modes produced by [`prepare_gpu_paints`], aligned by index with
/// `Scene::gpu_paints`.
#[derive(Default)]
#[doc(hidden)]
pub struct GpuPaintPreparation {
    modes: Vec<Option<GpuDrawMode>>,
}

impl GpuPaintPreparation {
    /// Returns the validated draw mode for `Scene::gpu_paints[index]`, or `None`
    /// if the surface was clipped out or failed preparation/mode selection.
    pub fn draw_mode(&self, index: usize) -> Option<GpuDrawMode> {
        self.modes.get(index).copied().flatten()
    }
}

/// Runs `prepare`, `finish_prepare`, and `draw_mode` across every visible surface
/// in `surfaces` before ordinary UI rendering starts.
#[doc(hidden)]
pub fn prepare_gpu_paints(
    surfaces: &[GpuPaintSurface],
    target_size: [u32; 2],
    sample_count: u32,
    capabilities: GpuCapabilities,
    mut callback: impl FnMut(
        &mut dyn ErasedGpuPainter,
        &GpuPaintPrimitive,
        GpuPaintTarget,
        GpuPreparationPhase,
    ) -> Result<()>,
) -> GpuPaintPreparation {
    let mut prepared: Vec<Option<GpuPaintTarget>> = Vec::with_capacity(surfaces.len());
    for surface in surfaces {
        let target = surface.draw.target(
            target_size,
            surface.bounds,
            surface.content_mask,
            sample_count,
        );
        let [_, _, width, height] = target.scissor_rect();
        if width == 0 || height == 0 {
            prepared.push(None);
            continue;
        }
        let ok = surface
            .draw
            .handle
            .invoke_prepare(|painter| {
                callback(painter, &surface.draw, target, GpuPreparationPhase::Prepare)
            })
            .is_ok();
        prepared.push(ok.then_some(target));
    }

    let mut modes = Vec::with_capacity(surfaces.len());
    for (surface, target) in surfaces.iter().zip(prepared) {
        let Some(target) = target else {
            modes.push(None);
            continue;
        };
        let finished = surface
            .draw
            .handle
            .invoke_prepare(|painter| {
                callback(
                    painter,
                    &surface.draw,
                    target,
                    GpuPreparationPhase::FinishPrepare,
                )
            })
            .is_ok();
        if !finished {
            modes.push(None);
            continue;
        }
        let mode = surface
            .draw
            .handle
            .select_draw_mode(capabilities, surface.draw.data.as_ref())
            .ok();
        modes.push(mode);
    }

    GpuPaintPreparation { modes }
}

pub(crate) fn unavailable(_: GpuPainterRegistration) -> Result<()> {
    anyhow::bail!("GPU painters are unavailable on this platform window")
}

impl Window {
    /// Registers a native [`GpuPainter`] on this window and returns a typed,
    /// window-scoped [`GpuPainterHandle`].
    pub fn register_gpu_painter<P: GpuPainter>(
        &mut self,
        painter: P,
    ) -> Result<GpuPainterHandle<P::Snapshot>> {
        let (handle, registration) = GpuPainterHandle::new(self.handle, painter);
        self.platform_window.register_gpu_painter(registration)?;
        Ok(handle)
    }

    /// Inserts a native GPU painter surface into the scene at the current paint
    /// order, content clip mask, and inherited element opacity.
    ///
    /// Prefer [`gpu_surface`] when building declarative element trees; call
    /// `paint_gpu` directly inside custom [`Element::paint`] implementations.
    pub fn paint_gpu<Snapshot: 'static>(
        &mut self,
        bounds: Bounds<Pixels>,
        handle: &GpuPainterHandle<Snapshot>,
        snapshot: Arc<Snapshot>,
    ) -> Result<()> {
        self.invalidator.debug_assert_paint();
        anyhow::ensure!(
            handle.owner().window_id() == self.handle.window_id(),
            "GPU painter belongs to another window"
        );
        let scale_factor = self.scale_factor();
        let opacity = self.element_opacity();
        self.next_frame.scene.insert_primitive(GpuPaintSurface {
            order: 0,
            bounds: self.snap_bounds(bounds),
            content_mask: self.snapped_content_mask(),
            draw: GpuPaintPrimitive {
                handle: handle.erase(),
                data: snapshot,
                scale_factor,
                opacity,
            },
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bounds, ContentMask, PrimitiveBatch, Quad, Scene, point, size};
    use std::cell::Cell;

    struct EmptyTestView;
    impl crate::Render for EmptyTestView {
        fn render(
            &mut self,
            _window: &mut Window,
            _cx: &mut crate::Context<Self>,
        ) -> impl crate::IntoElement {
            crate::div()
        }
    }

    fn test_window_owner() -> AnyWindowHandle {
        let mut cx = crate::TestAppContext::single();
        AnyWindowHandle::from(cx.add_window(|_, _| EmptyTestView))
    }

    struct DummyContext<'a> {
        tag: &'a mut Vec<&'static str>,
    }
    enum DummyContextFamily {}
    impl NativeGpuContextFamily for DummyContextFamily {
        type Context<'a> = DummyContext<'a>;
    }

    struct WrongContext<'a> {
        _value: &'a u32,
    }
    enum WrongContextFamily {}
    impl NativeGpuContextFamily for WrongContextFamily {
        type Context<'a> = WrongContext<'a>;
    }

    struct DummyPass<'a, 'pass> {
        log: &'a mut Vec<&'pass str>,
    }
    enum DummyPassFamily {}
    impl NativeGpuPassContextFamily for DummyPassFamily {
        type Context<'a, 'pass>
            = DummyPass<'a, 'pass>
        where
            'pass: 'a;
    }

    // Deliberately `!Send` (contains `Rc`) to verify that `GpuPainter` does not
    // require `unsafe impl Send` for platform-native handles like `objc2-metal`
    // or WebAssembly `wgpu` objects.
    struct RecordingPainter {
        events: Rc<RefCell<Vec<String>>>,
        backend: GpuBackend,
        mode: GpuDrawMode,
        fail_prepare: bool,
        fail_finish: bool,
        fail_draw: bool,
    }

    impl GpuPainter for RecordingPainter {
        type Snapshot = String;

        fn supports_backend(&self, backend: GpuBackend) -> bool {
            backend == self.backend
        }

        fn prepare(
            &mut self,
            context: &mut GpuPrepareContext<'_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            assert!(context.downcast_mut::<WrongContextFamily>().is_none());
            let native = context
                .downcast_mut::<DummyContextFamily>()
                .expect("expected dummy prepare context");
            native.tag.push("prepare");
            self.events.borrow_mut().push(format!("prepare:{snapshot}"));
            if self.fail_prepare {
                anyhow::bail!("prepare failed for {snapshot}");
            }
            Ok(())
        }

        fn finish_prepare(
            &mut self,
            context: &mut GpuPrepareContext<'_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let native = context
                .downcast_mut::<DummyContextFamily>()
                .expect("expected dummy finish context");
            native.tag.push("finish");
            self.events.borrow_mut().push(format!("finish:{snapshot}"));
            if self.fail_finish {
                anyhow::bail!("finish failed for {snapshot}");
            }
            Ok(())
        }

        fn draw_mode(
            &self,
            _capabilities: GpuCapabilities,
            _snapshot: &Self::Snapshot,
        ) -> GpuDrawMode {
            self.mode
        }

        fn draw_in_pass(
            &mut self,
            context: &mut GpuPassContext<'_, '_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let native = context
                .downcast_mut::<DummyPassFamily>()
                .expect("expected dummy pass context");
            native.log.push("shared");
            self.events.borrow_mut().push(format!("shared:{snapshot}"));
            if self.fail_draw {
                anyhow::bail!("shared draw failed for {snapshot}");
            }
            Ok(())
        }

        fn paint(
            &mut self,
            context: &mut GpuPaintContext<'_>,
            snapshot: &Self::Snapshot,
        ) -> Result<()> {
            let native = context
                .downcast_mut::<DummyContextFamily>()
                .expect("expected dummy paint context");
            native.tag.push("paint");
            self.events.borrow_mut().push(format!("paint:{snapshot}"));
            if self.fail_draw {
                anyhow::bail!("paint failed for {snapshot}");
            }
            Ok(())
        }

        fn reset(&mut self, reason: GpuResetReason) {
            self.events.borrow_mut().push(format!("reset:{reason:?}"));
        }
    }

    fn make_surface(
        handle: &GpuPainterHandle<String>,
        snapshot: &str,
        bounds: Bounds<ScaledPixels>,
        clip: Bounds<ScaledPixels>,
        opacity: f32,
    ) -> GpuPaintSurface {
        GpuPaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds: clip },
            draw: GpuPaintPrimitive {
                handle: handle.erase(),
                data: Arc::new(snapshot.to_string()),
                scale_factor: 2.0,
                opacity,
            },
        }
    }

    #[test]
    fn target_clamps_and_rounds_scissor_inward() {
        let primitive = GpuPaintPrimitive {
            handle: GpuPainterHandle::<String>::new(
                test_window_owner(),
                RecordingPainter {
                    events: Rc::default(),
                    backend: GpuBackend::Wgpu,
                    mode: GpuDrawMode::OwnPass,
                    fail_prepare: false,
                    fail_finish: false,
                    fail_draw: false,
                },
            )
            .0
            .erase(),
            data: Arc::new("s".to_string()),
            scale_factor: 2.0,
            opacity: 0.5,
        };
        let target = primitive.target(
            [100, 80],
            Bounds::new(
                point(ScaledPixels(-5.2), ScaledPixels(10.3)),
                size(ScaledPixels(60.0), ScaledPixels(80.0)),
            ),
            ContentMask {
                bounds: Bounds::new(
                    point(ScaledPixels(4.2), ScaledPixels(12.1)),
                    size(ScaledPixels(50.5), ScaledPixels(100.0)),
                ),
            },
            1,
        );
        assert_eq!(target.scale_factor, 2.0);
        assert_eq!(target.opacity, 0.5);
        assert_eq!(target.scissor_rect(), [5, 13, 49, 67]);
    }

    #[test]
    fn clamped_viewport_stays_inside_target_and_preserves_geometry() {
        let target = |bounds| GpuPaintTarget {
            size: [100, 80],
            bounds,
            clip: bounds,
            scale_factor: 1.0,
            sample_count: 1,
            opacity: 1.0,
        };

        let inside = Bounds::new(
            point(ScaledPixels(10.0), ScaledPixels(20.0)),
            size(ScaledPixels(30.0), ScaledPixels(40.0)),
        );
        let viewport = target(inside).clamped_viewport().unwrap();
        assert_eq!(viewport.rect, inside);
        assert_eq!(viewport.clip_scale, [1.0, 1.0]);
        assert_eq!(viewport.clip_offset, [0.0, 0.0]);

        // Partly left of and below the target.
        let bounds = Bounds::new(
            point(ScaledPixels(-20.0), ScaledPixels(60.0)),
            size(ScaledPixels(60.0), ScaledPixels(40.0)),
        );
        let viewport = target(bounds).clamped_viewport().unwrap();
        assert_eq!(
            viewport.rect,
            Bounds::new(
                point(ScaledPixels(0.0), ScaledPixels(60.0)),
                size(ScaledPixels(40.0), ScaledPixels(20.0)),
            )
        );
        // Maps normalized device coordinates through the clamped viewport
        // back to pixels, which must match the full-bounds viewport.
        let to_pixel = |ndc: [f32; 2]| {
            let x = ndc[0] * viewport.clip_scale[0] + viewport.clip_offset[0];
            let y = ndc[1] * viewport.clip_scale[1] + viewport.clip_offset[1];
            [
                viewport.rect.origin.x.0 + (x + 1.0) * 0.5 * viewport.rect.size.width.0,
                viewport.rect.origin.y.0 + (1.0 - y) * 0.5 * viewport.rect.size.height.0,
            ]
        };
        assert_eq!(to_pixel([-1.0, 1.0]), [-20.0, 60.0]);
        assert_eq!(to_pixel([1.0, -1.0]), [40.0, 100.0]);
        assert_eq!(to_pixel([0.0, 0.0]), [10.0, 80.0]);

        let outside = Bounds::new(
            point(ScaledPixels(200.0), ScaledPixels(0.0)),
            size(ScaledPixels(10.0), ScaledPixels(10.0)),
        );
        assert_eq!(target(outside).clamped_viewport(), None);
    }

    #[test]
    fn prepare_finish_mode_and_errors_follow_lifecycle() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let owner = test_window_owner();
        let (ok_handle, ok_reg) = GpuPainterHandle::new(
            owner,
            RecordingPainter {
                events: Rc::clone(&events),
                backend: GpuBackend::Wgpu,
                mode: GpuDrawMode::SharedPass,
                fail_prepare: false,
                fail_finish: false,
                fail_draw: false,
            },
        );
        let (fail_handle, fail_reg) = GpuPainterHandle::new(
            owner,
            RecordingPainter {
                events: Rc::clone(&events),
                backend: GpuBackend::Wgpu,
                mode: GpuDrawMode::OwnPass,
                fail_prepare: true,
                fail_finish: false,
                fail_draw: false,
            },
        );
        assert!(ok_reg.validate(GpuBackend::Wgpu).is_ok());
        assert!(ok_reg.validate(GpuBackend::D3D11).is_err());

        let registry = GpuPainterRegistry::default();
        registry.register(ok_reg);
        registry.register(fail_reg);

        let rect = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(32.0), ScaledPixels(32.0)),
        );
        let surfaces = vec![
            make_surface(&ok_handle, "first", rect, rect, 1.0),
            make_surface(&fail_handle, "broken", rect, rect, 1.0),
            make_surface(&ok_handle, "second", rect, rect, 0.75),
        ];

        let mut tags = Vec::new();
        let prep = prepare_gpu_paints(
            &surfaces,
            [64, 64],
            1,
            GpuBackend::Wgpu.capabilities(),
            |painter, draw, target, phase| {
                let mut dummy = DummyContext { tag: &mut tags };
                GpuPrepareContext::with_native::<DummyContextFamily, _>(
                    target,
                    GpuBackend::Wgpu,
                    &mut dummy,
                    |ctx| match phase {
                        GpuPreparationPhase::Prepare => {
                            painter.prepare_erased(ctx, draw.data.as_ref())
                        }
                        GpuPreparationPhase::FinishPrepare => {
                            painter.finish_prepare_erased(ctx, draw.data.as_ref())
                        }
                    },
                )
            },
        );

        assert_eq!(prep.draw_mode(0), Some(GpuDrawMode::SharedPass));
        assert_eq!(prep.draw_mode(1), None);
        assert_eq!(prep.draw_mode(2), Some(GpuDrawMode::SharedPass));
        assert_eq!(
            *events.borrow(),
            vec![
                "prepare:first",
                "prepare:broken",
                "prepare:second",
                "finish:first",
                "finish:second",
            ]
        );
        assert!(
            fail_handle
                .status()
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("prepare failed"))
        );

        let mut pass_log: Vec<&'static str> = Vec::new();
        let target =
            surfaces[0]
                .draw
                .target([64, 64], surfaces[0].bounds, surfaces[0].content_mask, 1);
        surfaces[0]
            .draw
            .handle
            .invoke(|painter| {
                let mut pass = DummyPass { log: &mut pass_log };
                GpuPassContext::with_native::<DummyPassFamily, _>(
                    target,
                    GpuBackend::Wgpu,
                    &mut pass,
                    |ctx| painter.draw_in_pass_erased(ctx, surfaces[0].draw.data.as_ref()),
                )
            })
            .unwrap();
        assert_eq!(pass_log, vec!["shared"]);
        assert_eq!(ok_handle.status().encoded, 1);

        // Unsupported mode on D3D11 is rejected and recorded as an error.
        let d3d_prep = prepare_gpu_paints(
            &surfaces[..1],
            [64, 64],
            1,
            GpuBackend::D3D11.capabilities(),
            |_, _, _, _| Ok(()),
        );
        assert_eq!(d3d_prep.draw_mode(0), None);
        assert!(
            ok_handle
                .status()
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("not supported"))
        );

        registry.reset(GpuResetReason::DeviceReplaced);
        assert_eq!(ok_handle.status().resets, 1);
        assert_eq!(fail_handle.status().resets, 1);

        // WindowDestroyed drains the registry so repeated destroy + Drop is idempotent.
        registry.reset(GpuResetReason::WindowDestroyed);
        registry.reset(GpuResetReason::WindowDestroyed);
        assert_eq!(ok_handle.status().resets, 2);
        assert_eq!(fail_handle.status().resets, 2);
    }

    #[test]
    fn scene_orders_layers_and_replays_gpu_paints() {
        let owner = test_window_owner();
        let (handle, _reg) = GpuPainterHandle::new(
            owner,
            RecordingPainter {
                events: Rc::default(),
                backend: GpuBackend::Wgpu,
                mode: GpuDrawMode::OwnPass,
                fail_prepare: false,
                fail_finish: false,
                fail_draw: false,
            },
        );
        let rect = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(40.0), ScaledPixels(40.0)),
        );

        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(Quad {
            bounds: rect,
            content_mask: ContentMask { bounds: rect },
            ..Default::default()
        });
        scene.insert_primitive(make_surface(&handle, "mid", rect, rect, 1.0));
        scene.insert_primitive(Quad {
            bounds: rect,
            content_mask: ContentMask { bounds: rect },
            ..Default::default()
        });
        scene.pop_layer();
        scene.finish();

        assert_eq!(scene.opaque_quads_end_before_gpu_paint(0), 1);
        assert_eq!(scene.opaque_quads_end_before_gpu_paint(1), 2);

        let batches: Vec<_> = scene.batches().collect();
        assert_eq!(batches.len(), 3);
        assert!(matches!(&batches[0], PrimitiveBatch::Quads(r) if *r == (0..1)));
        assert!(matches!(&batches[1], PrimitiveBatch::GpuPaints(r) if *r == (0..1)));
        assert!(matches!(&batches[2], PrimitiveBatch::Quads(r) if *r == (1..2)));

        let mut replayed = Scene::default();
        replayed.replay(0..scene.len(), &scene);
        replayed.finish();
        let replayed_batches: Vec<_> = replayed.batches().collect();
        assert_eq!(replayed_batches.len(), 3);
        assert!(matches!(&replayed_batches[0], PrimitiveBatch::Quads(r) if *r == (0..1)));
        assert!(matches!(&replayed_batches[1], PrimitiveBatch::GpuPaints(r) if *r == (0..1)));
        assert!(matches!(&replayed_batches[2], PrimitiveBatch::Quads(r) if *r == (1..2)));
    }

    #[crate::test]
    fn paint_gpu_rejects_cross_window_handle_and_gpu_surface_paints_own_window(
        cx: &mut crate::TestAppContext,
    ) {
        let window_a = cx.add_window(|_, _| EmptyTestView);
        let handle_a_owner = AnyWindowHandle::from(window_a);
        let (painter_handle, _reg) = GpuPainterHandle::new(
            handle_a_owner,
            RecordingPainter {
                events: Rc::default(),
                backend: GpuBackend::Wgpu,
                mode: GpuDrawMode::OwnPass,
                fail_prepare: false,
                fail_finish: false,
                fail_draw: false,
            },
        );

        let checked = Rc::new(Cell::new(0usize));
        let checked_clone = Rc::clone(&checked);
        struct CrossWindowView {
            handle: GpuPainterHandle<String>,
            checked: Rc<Cell<usize>>,
        }
        impl crate::Render for CrossWindowView {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut crate::Context<Self>,
            ) -> impl crate::IntoElement {
                let handle = self.handle.clone();
                let checked = Rc::clone(&self.checked);
                crate::canvas(
                    |_, _, _| {},
                    move |bounds, _, window, _| {
                        let result = window.paint_gpu(bounds, &handle, Arc::new("snap".into()));
                        assert!(result.is_err());
                        checked.set(checked.get() + 1);
                    },
                )
                .size(crate::px(32.0))
            }
        }

        let _window_b = cx.add_window(move |_, _| CrossWindowView {
            handle: painter_handle,
            checked: checked_clone,
        });
        cx.run_until_parked();
        assert!(checked.get() >= 1);
    }

    #[test]
    fn prepare_skips_fully_clipped_and_subpixel_surfaces() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let owner = test_window_owner();
        let (handle, _reg) = GpuPainterHandle::new(
            owner,
            RecordingPainter {
                events: Rc::clone(&events),
                backend: GpuBackend::Wgpu,
                mode: GpuDrawMode::SharedPass,
                fail_prepare: false,
                fail_finish: false,
                fail_draw: false,
            },
        );

        let offscreen = Bounds::new(
            point(ScaledPixels(100.0), ScaledPixels(100.0)),
            size(ScaledPixels(20.0), ScaledPixels(20.0)),
        );
        let subpixel = Bounds::new(
            point(ScaledPixels(10.3), ScaledPixels(10.3)),
            size(ScaledPixels(0.4), ScaledPixels(0.4)),
        );
        let surfaces = vec![
            make_surface(&handle, "offscreen", offscreen, offscreen, 1.0),
            make_surface(&handle, "subpixel", subpixel, subpixel, 1.0),
        ];

        let prep = prepare_gpu_paints(
            &surfaces,
            [64, 64],
            1,
            GpuBackend::Wgpu.capabilities(),
            |painter, draw, target, phase| {
                let mut tags = Vec::new();
                let mut dummy = DummyContext { tag: &mut tags };
                GpuPrepareContext::with_native::<DummyContextFamily, _>(
                    target,
                    GpuBackend::Wgpu,
                    &mut dummy,
                    |ctx| match phase {
                        GpuPreparationPhase::Prepare => {
                            painter.prepare_erased(ctx, draw.data.as_ref())
                        }
                        GpuPreparationPhase::FinishPrepare => {
                            painter.finish_prepare_erased(ctx, draw.data.as_ref())
                        }
                    },
                )
            },
        );
        assert_eq!(prep.draw_mode(0), None);
        assert_eq!(prep.draw_mode(1), None);
        assert!(events.borrow().is_empty());
    }

    #[test]
    fn finish_prepare_failure_skips_draw_mode_and_subsequent_draw_clears_error() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let owner = test_window_owner();
        let (handle, _reg) = GpuPainterHandle::new(
            owner,
            RecordingPainter {
                events: Rc::clone(&events),
                backend: GpuBackend::Wgpu,
                mode: GpuDrawMode::OwnPass,
                fail_prepare: false,
                fail_finish: true,
                fail_draw: false,
            },
        );
        let rect = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(16.0), ScaledPixels(16.0)),
        );
        let surfaces = vec![make_surface(&handle, "vp", rect, rect, 1.0)];

        let prep = prepare_gpu_paints(
            &surfaces,
            [64, 64],
            1,
            GpuBackend::Wgpu.capabilities(),
            |painter, draw, target, phase| {
                let mut tags = Vec::new();
                let mut dummy = DummyContext { tag: &mut tags };
                GpuPrepareContext::with_native::<DummyContextFamily, _>(
                    target,
                    GpuBackend::Wgpu,
                    &mut dummy,
                    |ctx| match phase {
                        GpuPreparationPhase::Prepare => {
                            painter.prepare_erased(ctx, draw.data.as_ref())
                        }
                        GpuPreparationPhase::FinishPrepare => {
                            painter.finish_prepare_erased(ctx, draw.data.as_ref())
                        }
                    },
                )
            },
        );
        assert_eq!(prep.draw_mode(0), None);
        assert_eq!(*events.borrow(), vec!["prepare:vp", "finish:vp"]);
        assert!(
            handle
                .status()
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("finish failed"))
        );

        let target =
            surfaces[0]
                .draw
                .target([64, 64], surfaces[0].bounds, surfaces[0].content_mask, 1);
        surfaces[0]
            .draw
            .handle
            .invoke(|painter| {
                let mut tags = Vec::new();
                let mut dummy = DummyContext { tag: &mut tags };
                GpuPaintContext::with_native::<DummyContextFamily, _>(
                    target,
                    GpuBackend::Wgpu,
                    &mut dummy,
                    |ctx| painter.paint_erased(ctx, surfaces[0].draw.data.as_ref()),
                )
            })
            .unwrap();
        let status = handle.status();
        assert_eq!(status.encoded, 1);
        assert!(status.last_error.is_none());
    }

    #[test]
    fn dropped_painter_handle_is_pruned_from_registry() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let owner = test_window_owner();
        let (handle, reg) = GpuPainterHandle::new(
            owner,
            RecordingPainter {
                events: Rc::clone(&events),
                backend: GpuBackend::D3D11,
                mode: GpuDrawMode::OwnPass,
                fail_prepare: false,
                fail_finish: false,
                fail_draw: false,
            },
        );
        let registry = GpuPainterRegistry::default();
        registry.register(reg);
        drop(handle);

        registry.reset(GpuResetReason::DeviceReplaced);
        assert!(events.borrow().is_empty());
    }

    #[test]
    fn default_painter_callbacks_and_reentrancy_return_errors() {
        struct MinimalPainter;
        impl GpuPainter for MinimalPainter {
            type Snapshot = ();
            fn supports_backend(&self, _: GpuBackend) -> bool {
                true
            }
            fn reset(&mut self, _: GpuResetReason) {}
        }

        let owner = test_window_owner();
        let (handle, _reg) = GpuPainterHandle::new(owner, MinimalPainter);
        let rect = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(16.0), ScaledPixels(16.0)),
        );
        let target = GpuPaintTarget {
            size: [32, 32],
            bounds: rect,
            clip: rect,
            scale_factor: 1.0,
            sample_count: 1,
            opacity: 1.0,
        };

        let erased = handle.erase();
        let shared_err = erased.invoke(|painter| {
            let mut log: Vec<&'static str> = Vec::new();
            let mut pass = DummyPass { log: &mut log };
            GpuPassContext::with_native::<DummyPassFamily, _>(
                target,
                GpuBackend::Wgpu,
                &mut pass,
                |ctx| painter.draw_in_pass_erased(ctx, &()),
            )
        });
        assert!(shared_err.is_err());

        let own_err = erased.invoke(|painter| {
            let mut tags = Vec::new();
            let mut dummy = DummyContext { tag: &mut tags };
            GpuPaintContext::with_native::<DummyContextFamily, _>(
                target,
                GpuBackend::Wgpu,
                &mut dummy,
                |ctx| painter.paint_erased(ctx, &()),
            )
        });
        assert!(own_err.is_err());

        // Reentering the same painter while borrowed reports an error instead of panicking.
        let inner_erased = erased.clone();
        let reentrant_err = erased.invoke(|_| inner_erased.invoke(|_| Ok(())));
        assert!(reentrant_err.is_err_and(|e| e.to_string().contains("cannot be reentered")));
    }

    #[test]
    fn scene_preserves_interleaved_gpu_paints_and_quads_across_replay() {
        let owner = test_window_owner();
        let (handle, _reg) = GpuPainterHandle::new(
            owner,
            RecordingPainter {
                events: Rc::default(),
                backend: GpuBackend::Wgpu,
                mode: GpuDrawMode::OwnPass,
                fail_prepare: false,
                fail_finish: false,
                fail_draw: false,
            },
        );
        let rect = Bounds::new(
            point(ScaledPixels(0.0), ScaledPixels(0.0)),
            size(ScaledPixels(40.0), ScaledPixels(40.0)),
        );

        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(Quad {
            bounds: rect,
            content_mask: ContentMask { bounds: rect },
            ..Default::default()
        });
        scene.insert_primitive(make_surface(&handle, "vp1", rect, rect, 1.0));
        scene.insert_primitive(Quad {
            bounds: rect,
            content_mask: ContentMask { bounds: rect },
            ..Default::default()
        });
        scene.insert_primitive(make_surface(&handle, "vp2", rect, rect, 0.5));
        scene.insert_primitive(Quad {
            bounds: rect,
            content_mask: ContentMask { bounds: rect },
            ..Default::default()
        });
        scene.pop_layer();
        scene.finish();

        let assert_order = |s: &Scene| {
            let batches: Vec<_> = s.batches().collect();
            assert_eq!(batches.len(), 5);
            assert!(matches!(&batches[0], PrimitiveBatch::Quads(r) if *r == (0..1)));
            assert!(matches!(&batches[1], PrimitiveBatch::GpuPaints(r) if *r == (0..1)));
            assert!(matches!(&batches[2], PrimitiveBatch::Quads(r) if *r == (1..2)));
            assert!(matches!(&batches[3], PrimitiveBatch::GpuPaints(r) if *r == (1..2)));
            assert!(matches!(&batches[4], PrimitiveBatch::Quads(r) if *r == (2..3)));
            assert_eq!(s.opaque_quads_end_before_gpu_paint(0), 1);
            assert_eq!(s.opaque_quads_end_before_gpu_paint(1), 2);
            assert_eq!(s.opaque_quads_end_before_gpu_paint(2), 3);
            assert_eq!(s.gpu_paints[0].draw.opacity, 1.0);
            assert_eq!(s.gpu_paints[1].draw.opacity, 0.5);
        };

        assert_order(&scene);

        let mut replayed = Scene::default();
        replayed.replay(0..scene.len(), &scene);
        replayed.finish();
        assert_order(&replayed);
    }
}
