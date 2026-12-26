//! The main view drawn in one render pass instead of Bevy's two (opaque, then transparent).
//!
//! Between its two passes Bevy writes every sample of the picture and of the depth out to memory and
//! reads them back in: at 1920x1080 with 4x MSAA that's about 100 MB each way, every frame, and
//! neither is looked at again once the last pass has resolved the picture. A GPU that works in tiles
//! (Apple's) can keep them on the chip for the whole pass and throw them away at the end. The same
//! things are drawn in the same order, so the picture is the same.
//!
//! LIBERTY_SPLIT_PASSES keeps Bevy's own passes, to compare.

use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::core_pipeline::core_3d::{AlphaMask3d, Opaque3d, Transparent3d};
use bevy::ecs::query::QueryItem;
use bevy::prelude::*;
use bevy::render::RenderApp;
use bevy::render::camera::ExtractedCamera;
use bevy::render::diagnostic::RecordDiagnostics;
use bevy::render::render_graph::{NodeRunError, RenderGraph, RenderGraphContext, RenderLabel, ViewNode, ViewNodeRunner};
use bevy::render::render_phase::{TrackedRenderPass, ViewBinnedRenderPhases, ViewSortedRenderPhases};
use bevy::render::render_resource::{CommandEncoderDescriptor, RenderPassDescriptor, StoreOp};
use bevy::render::renderer::RenderContext;
use bevy::render::view::{ExtractedView, ViewDepthTexture, ViewTarget};

pub struct OnePassPlugin;

impl Plugin for OnePassPlugin {
    fn build(&self, _app: &mut App) {}

    /// Once every plugin has put its nodes in the graph.
    fn finish(&self, app: &mut App) {
        if std::env::var("LIBERTY_SPLIT_PASSES").is_ok() {
            return;
        }
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
        let world = render_app.world_mut();
        let node = ViewNodeRunner::<OnePassNode>::from_world(world);
        let mut graph = world.resource_mut::<RenderGraph>();
        let Some(graph) = graph.get_sub_graph_mut(Core3d) else { return };
        // The transmissive pass (glass that bends what's behind it) draws nothing here: no material uses it.
        for old in [Node3d::MainOpaquePass, Node3d::MainTransmissivePass, Node3d::MainTransparentPass] {
            if let Err(err) = graph.remove_node(old) {
                warn!("one-pass drawing: {err}");
            }
        }
        graph.add_node(OnePassLabel, node);
        graph.add_node_edges((Node3d::StartMainPass, OnePassLabel, Node3d::EndMainPass));
    }
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct OnePassLabel;

#[derive(Default)]
struct OnePassNode;

impl ViewNode for OnePassNode {
    type ViewQuery = (&'static ExtractedCamera, &'static ExtractedView, &'static ViewTarget, &'static ViewDepthTexture);

    fn run<'w>(
        &self,
        graph: &mut RenderGraphContext,
        ctx: &mut RenderContext<'w>,
        (camera, view, target, depth): QueryItem<'w, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        let view_id = &view.retained_view_entity;
        let opaque = world.get_resource::<ViewBinnedRenderPhases<Opaque3d>>().and_then(|p| p.get(view_id));
        let masked = world.get_resource::<ViewBinnedRenderPhases<AlphaMask3d>>().and_then(|p| p.get(view_id));
        let transparent = world.get_resource::<ViewSortedRenderPhases<Transparent3d>>().and_then(|p| p.get(view_id));

        let mut color = target.get_color_attachment();
        if color.resolve_target.is_some() {
            // the resolved picture is all that's used from here on, not the samples it came from
            color.ops.store = StoreOp::Discard;
        }
        let color = [Some(color)];
        let depth_stencil_attachment = Some(depth.get_attachment(StoreOp::Discard));
        let diagnostics = ctx.diagnostic_recorder();
        let view_entity = graph.view_entity();
        ctx.add_command_buffer_generation_task(move |device| {
            let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor { label: Some("one_pass_encoder") });
            let pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("one_pass_3d"),
                color_attachments: &color,
                depth_stencil_attachment,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            let mut pass = TrackedRenderPass::new(&device, pass);
            let span = diagnostics.pass_span(&mut pass, "one_pass_3d");
            if let Some(viewport) = camera.viewport.as_ref() {
                pass.set_camera_viewport(viewport);
            }
            // Bevy's order: solid, cut out, then see-through from the back to the front
            if let Some(phase) = opaque.filter(|p| !p.is_empty()) {
                if let Err(err) = phase.render(&mut pass, world, view_entity) {
                    error!("opaque phase: {err:?}");
                }
            }
            if let Some(phase) = masked.filter(|p| !p.is_empty()) {
                if let Err(err) = phase.render(&mut pass, world, view_entity) {
                    error!("cut-out phase: {err:?}");
                }
            }
            if let Some(phase) = transparent.filter(|p| !p.items.is_empty()) {
                if let Err(err) = phase.render(&mut pass, world, view_entity) {
                    error!("transparent phase: {err:?}");
                }
            }
            span.end(&mut pass);
            drop(pass);
            encoder.finish()
        });
        Ok(())
    }
}
