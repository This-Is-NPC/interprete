use axum::http::header::{CONTENT_TYPE, HeaderValue};
use axum::response::{IntoResponse, Response};

const PLAYGROUND_HTML: &str = include_str!("playground.html");

/// Serves the built-in single-file offline web playground at `GET /`.
pub async fn index() -> Response {
    let mut resp = PLAYGROUND_HTML.into_response();
    resp.headers_mut().insert(
        CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    resp
}
