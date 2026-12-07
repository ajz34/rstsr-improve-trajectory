---
name: rust-panic-payload-inline-captures
description: A `panic!` whose format string uses only inline captured identifiers yields a `fmt::Arguments` payload, not `String`/`&str` — `downcast_ref::<String>()` after `catch_unwind` returns None; capture the text with a panic hook
metadata:
  type: reference
---

Observed 2026-12-07 while checking generated rstsr-ffi loaders: `panic!(r#"… {MOD_NAME} … {candidates:#?}"#)` with only inline captures gives a payload that is neither `String` nor `&'static str`, so the usual `downcast_ref::<String>().or_else(|| downcast_ref::<&str>())` produced an empty message, while a sibling `panic!` with one positional argument (`{:?}, loaded_library_paths()`) gave a `String`. Reliable capture: `std::panic::set_hook(Box::new(|info| { *CAPTURED.lock().unwrap() = info.to_string(); }))` before `catch_unwind` (a `Mutex<String>` static). A no-op hook is the way to silence the default message. Related: `oncelock-reporting-inside-init`.
