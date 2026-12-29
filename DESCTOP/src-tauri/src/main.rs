#![cfg_attr(all(not(debug_assertions), not(test)), windows_subsystem = "windows")]

mod chess;
mod engine;

use std::sync::Mutex;
use engine::{Engine, Thought};
use tauri::path::BaseDirectory;
use tauri::{AppHandle, Manager};

#[tauri::command]
async fn think(app: AppHandle, fen: Option<String>, moves: Vec<String>) -> Result<Thought, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<Mutex<Engine>>();
        let mut engine = state
            .lock()
            .map_err(|_| "dvigatel ishdan chiqdi".to_string())?;
        engine.think(fen.as_deref(), &moves)
    })
    .await
    .map_err(|e| e.to_string())?
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let model = app
                .path()
                .resolve("models/rej1.onnx", BaseDirectory::Resource)?;
            let engine = Engine::load(&model)?;
            app.manage(Mutex::new(engine));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![think])
        .run(tauri::generate_context!())
        .expect("chess_ai ishga tushmadi");
}
