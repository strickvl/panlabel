//! Integration tests for Label Studio JSON format support.

use panlabel::ir::io_label_studio_json::{
    from_label_studio_str, read_label_studio_json, to_label_studio_string,
};

#[test]
fn label_studio_write_then_read_roundtrip_semantic() {
    let dataset = read_label_studio_json(std::path::Path::new(
        "tests/fixtures/sample_valid.label_studio.json",
    ))
    .expect("read label-studio fixture");

    let json = to_label_studio_string(&dataset).expect("serialize label-studio");
    let restored = from_label_studio_str(&json).expect("parse serialized label-studio");

    assert_eq!(dataset.images.len(), restored.images.len());
    assert_eq!(dataset.categories.len(), restored.categories.len());
    assert_eq!(dataset.annotations.len(), restored.annotations.len());

    let mut left_categories: Vec<_> = dataset
        .categories
        .iter()
        .map(|cat| cat.name.clone())
        .collect();
    let mut right_categories: Vec<_> = restored
        .categories
        .iter()
        .map(|cat| cat.name.clone())
        .collect();
    left_categories.sort();
    right_categories.sort();
    assert_eq!(left_categories, right_categories);

    let mut left_boxes: Vec<_> = dataset
        .annotations
        .iter()
        .map(|ann| {
            (
                ann.image_id.as_u64(),
                ann.category_id.as_u64(),
                ann.bbox.xmin(),
                ann.bbox.ymin(),
                ann.bbox.xmax(),
                ann.bbox.ymax(),
                ann.confidence,
            )
        })
        .collect();
    let mut right_boxes: Vec<_> = restored
        .annotations
        .iter()
        .map(|ann| {
            (
                ann.image_id.as_u64(),
                ann.category_id.as_u64(),
                ann.bbox.xmin(),
                ann.bbox.ymin(),
                ann.bbox.xmax(),
                ann.bbox.ymax(),
                ann.confidence,
            )
        })
        .collect();

    left_boxes.sort_by(|a, b| a.partial_cmp(b).expect("finite values"));
    right_boxes.sort_by(|a, b| a.partial_cmp(b).expect("finite values"));

    assert_eq!(left_boxes.len(), right_boxes.len());
    for (left, right) in left_boxes.iter().zip(right_boxes.iter()) {
        assert_eq!(left.0, right.0);
        assert_eq!(left.1, right.1);
        assert!((left.2 - right.2).abs() < 1e-6);
        assert!((left.3 - right.3).abs() < 1e-6);
        assert!((left.4 - right.4).abs() < 1e-6);
        assert!((left.5 - right.5).abs() < 1e-6);
        match (left.6, right.6) {
            (Some(a), Some(b)) => assert!((a - b).abs() < 1e-12),
            (None, None) => {}
            _ => panic!("confidence mismatch: left={:?} right={:?}", left.6, right.6),
        }
    }
}

#[test]
fn label_studio_legacy_completions_fixture_is_supported() {
    let dataset = read_label_studio_json(std::path::Path::new(
        "tests/fixtures/sample_legacy_completions.label_studio.json",
    ))
    .expect("read legacy completions fixture");

    assert_eq!(dataset.images.len(), 1);
    assert_eq!(dataset.categories.len(), 1);
    assert_eq!(dataset.annotations.len(), 1);
    assert_eq!(dataset.images[0].file_name, "legacy_img.jpg");
    assert_eq!(dataset.categories[0].name, "legacy_cat");
}

#[test]
fn label_studio_value_rotation_converts_to_expected_coco_envelope() {
    use panlabel::conversion::{build_conversion_report, ConversionIssueCode, Format};
    use panlabel::ir::io_coco_json::to_coco_string;

    let input = r#"[{"data":{"image":"img.jpg"},"annotations":[{"result":[{"type":"rectanglelabels","original_width":200,"original_height":100,"image_rotation":0,"value":{"x":50,"y":50,"width":20,"height":10,"rotation":90,"rectanglelabels":["box"]}}]}]}]"#;

    let dataset = from_label_studio_str(input).expect("parse rotated label-studio json");
    let report = build_conversion_report(&dataset, Format::LabelStudio, Format::Coco);
    assert!(report.is_lossy());
    assert!(report
        .issues
        .iter()
        .any(|i| i.code == ConversionIssueCode::LabelStudioRotationDropped));

    let coco_str = to_coco_string(&dataset).expect("serialize coco");
    let coco: serde_json::Value = serde_json::from_str(&coco_str).expect("parse coco json");
    let bbox = coco["annotations"][0]["bbox"]
        .as_array()
        .expect("coco bbox array");
    let coords: Vec<f64> = bbox
        .iter()
        .map(|v| v.as_f64().expect("bbox number"))
        .collect();

    assert_eq!(coords.len(), 4);
    assert!((coords[0] - 90.0).abs() < 1e-9, "x={}", coords[0]);
    assert!((coords[1] - 50.0).abs() < 1e-9, "y={}", coords[1]);
    assert!((coords[2] - 10.0).abs() < 1e-9, "w={}", coords[2]);
    assert!((coords[3] - 40.0).abs() < 1e-9, "h={}", coords[3]);
}

#[test]
fn label_studio_rotated_fixture_uses_value_rotation_and_top_left_pivot() {
    let dataset = read_label_studio_json(std::path::Path::new(
        "tests/fixtures/sample_rotated.label_studio.json",
    ))
    .expect("read rotated label-studio fixture");

    assert_eq!(dataset.annotations.len(), 1);
    let ann = &dataset.annotations[0];
    assert_eq!(
        ann.attributes.get("ls_rotation_deg"),
        Some(&"30".to_string())
    );

    // 100x200 image, x=20% (20px), y=20% (40px), width=30% (30px), height=40% (80px), rotation=30 deg CW
    // Envelope: xmin = -20, ymin = 40, xmax = 20 + 15*sqrt(3), ymax = 55 + 40*sqrt(3)
    let sqrt3 = 3.0_f64.sqrt();
    assert!((ann.bbox.xmin() - (-20.0)).abs() < 1e-9);
    assert!((ann.bbox.ymin() - 40.0).abs() < 1e-9);
    assert!((ann.bbox.xmax() - (20.0 + 15.0 * sqrt3)).abs() < 1e-9);
    assert!((ann.bbox.ymax() - (55.0 + 40.0 * sqrt3)).abs() < 1e-9);
}
