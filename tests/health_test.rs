use axum::{
    body::Body,
    http::{header, Request, StatusCode},
};
use ferroswitch::server::{build_router, HealthResponse};
use http_body_util::BodyExt;
use tower::ServiceExt;

#[tokio::test]
async fn health_endpoint_returns_ok_json() {
    let app = build_router();

    let response = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/health")
                .body(Body::empty())
                .expect("valid request"),
        )
        .await
        .expect("router response");

    assert_eq!(response.status(), StatusCode::OK);
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        content_type.starts_with("application/json"),
        "unexpected content-type: {content_type}"
    );

    let body_bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let payload: HealthResponse =
        serde_json::from_slice(&body_bytes).expect("valid HealthResponse JSON");

    assert_eq!(payload.status, "ok");
    assert_eq!(
        payload.components.get("server").map(String::as_str),
        Some("ok")
    );
}
