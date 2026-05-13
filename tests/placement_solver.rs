//! Runs the placement solver against three canned hardware profiles
//! (M1 Max, Arrow Lake-U, hypothetical Arc 64 GB) on a synthetic
//! tiny-llama GGUF. Asserts that the produced `InferenceMode` matches
//! expectations for each hardware. Acts as a regression sensor for the
//! solver: any change that breaks mode selection across these three
//! profiles will fail loudly without needing real models.

mod common;

use hypura::model::gguf::GgufFile;
use hypura::scheduler::placement::compute_placement_with_context;
use hypura::scheduler::types::InferenceMode;

#[test]
fn tiny_model_fits_full_resident_on_all_three_profiles() {
    // A ~80 KB synthetic model trivially fits in every profile's GPU/RAM
    // budget; placement should choose FullResident for all three.
    let tmp = tempfile::tempdir().unwrap();
    let path = common::write_tiny_gguf(&tmp);
    let gguf = GgufFile::open(&path).unwrap();

    for (label, hw) in [
        ("m1max", common::m1_max_profile()),
        ("arrowlake", common::arrowlake_u_profile()),
        ("arc64g", common::arc_64g_profile()),
    ] {
        let plan =
            compute_placement_with_context(&gguf, &hw, 2048).expect(label);
        assert_eq!(
            plan.inference_mode,
            InferenceMode::FullResident,
            "profile {label} chose {:?}, expected FullResident",
            plan.inference_mode,
        );
        // Tier assignments should cover every tensor.
        assert_eq!(plan.tier_assignments.len(), gguf.tensors.len());
    }
}

#[test]
fn cost_model_auto_selects_intel_uma_on_linux_sycl() {
    use hypura::config::PlacementCostModel;
    use hypura::scheduler::cost_model::select_cost_model;

    let model = select_cost_model(PlacementCostModel::Auto, &common::arrowlake_u_profile());
    assert_eq!(model.name(), "intel_uma_v1");

    let model = select_cost_model(PlacementCostModel::Auto, &common::m1_max_profile());
    assert_eq!(model.name(), "apple_silicon_v1");

    let model = select_cost_model(PlacementCostModel::Auto, &common::arc_64g_profile());
    assert_eq!(model.name(), "intel_uma_v1");
}

#[test]
fn explicit_intel_uma_overrides_macos_default() {
    use hypura::config::PlacementCostModel;
    use hypura::scheduler::cost_model::select_cost_model;

    let model = select_cost_model(PlacementCostModel::IntelUma, &common::m1_max_profile());
    assert_eq!(model.name(), "intel_uma_v1");
}
