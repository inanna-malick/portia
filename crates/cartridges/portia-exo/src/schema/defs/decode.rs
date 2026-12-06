use super::*;

pub(super) fn ensure_only_allowed_keys(
    args: &Map<String, Value>,
    channel: ExoChannel,
    allowed: &[&str],
) -> Result<(), ModelVisibleToolError> {
    for key in args.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: format!("unknown field {key:?} in `{channel}` args"),
            });
        }
    }
    Ok(())
}

pub(super) fn decode_required_string(
    args: &Map<String, Value>,
    field: &str,
    require_nonempty: bool,
) -> Result<String, ModelVisibleToolError> {
    let val = args
        .get(field)
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("missing required string field {field:?}"),
        })?;
    decode_string_value(val, field, require_nonempty)
}

pub(super) fn decode_optional_string(
    args: &Map<String, Value>,
    field: &str,
    require_nonempty: bool,
) -> Result<Option<String>, ModelVisibleToolError> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => decode_string_value(val, field, require_nonempty).map(Some),
    }
}

pub(super) fn decode_string_value(
    val: &Value,
    field: &str,
    require_nonempty: bool,
) -> Result<String, ModelVisibleToolError> {
    let s = val
        .as_str()
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be a JSON string"),
        })?;
    if s.contains('\0') {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must not contain NUL bytes"),
        });
    }
    if require_nonempty && s.is_empty() {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be non-empty"),
        });
    }
    Ok(s.to_owned())
}

pub(super) fn decode_rel_path_value(
    val: &Value,
    field: &str,
) -> Result<WorkspaceRelPath, ModelVisibleToolError> {
    let raw = decode_string_value(val, field, true)?;
    crate::schema::wire_codec::strict_rel_path(&raw, field)
}

pub(super) fn decode_actor_id_value(val: &Value, field: &str) -> Result<ActorId, ModelVisibleToolError> {
    let raw = decode_string_value(val, field, true)?;
    ActorId::new(raw).map_err(|e| ModelVisibleToolError::InvalidToolJson {
        detail: format!("invalid ActorId in {field:?}: {e}"),
    })
}

pub(super) fn decode_optional_u64(
    args: &Map<String, Value>,
    field: &str,
    min_val: u64,
) -> Result<Option<u64>, ModelVisibleToolError> {
    let Some(val) = args.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let n = val
        .as_u64()
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be an integer >= {min_val}"),
        })?;
    if n < min_val {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} ({n}) must be >= {min_val}"),
        });
    }
    Ok(Some(n))
}

pub(super) fn decode_optional_usize(
    args: &Map<String, Value>,
    field: &str,
    min_val: u64,
) -> Result<Option<usize>, ModelVisibleToolError> {
    match decode_optional_u64(args, field, min_val)? {
        None => Ok(None),
        Some(n) => usize::try_from(n)
            .map(Some)
            .map_err(|_| ModelVisibleToolError::InvalidToolJson {
                detail: format!("field {field:?} ({n}) overflows usize"),
            }),
    }
}

pub(super) fn decode_optional_bool(
    args: &Map<String, Value>,
    field: &str,
) -> Result<Option<bool>, ModelVisibleToolError> {
    let Some(val) = args.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    val.as_bool()
        .map(Some)
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be a JSON boolean"),
        })
}

pub(super) fn decode_line_span_strict(
    args: &Map<String, Value>,
) -> Result<LineSpanSpec, ModelVisibleToolError> {
    ensure_only_allowed_keys(args, ExoChannel::Read, &["path", "lo", "hi"])?;
    let path_val = args
        .get("path")
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: "missing required field \"path\" in read span".to_string(),
        })?;
    let path = decode_rel_path_value(path_val, "path")?;
    let lo = decode_optional_usize(args, "lo", 1)?;
    let hi = decode_optional_usize(args, "hi", 1)?;
    if let (Some(l), Some(h)) = (lo, hi) {
        if l > h {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: format!("read span lo ({l}) must be <= hi ({h})"),
            });
        }
    }
    Ok(LineSpanSpec { path, lo, hi })
}

pub(super) fn decode_single_edit_strict(
    args: &Map<String, Value>,
) -> Result<SingleFileEdit, ModelVisibleToolError> {
    ensure_only_allowed_keys(args, ExoChannel::Edit, &["path", "old", "new", "replace_all"])?;
    let path_val = args
        .get("path")
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: "missing required field \"path\" in edit".to_string(),
        })?;
    let path = decode_rel_path_value(path_val, "path")?;
    let old = decode_required_string(args, "old", false)?;
    let new = decode_required_string(args, "new", false)?;
    if old == new {
        return Err(ModelVisibleToolError::NoOpEdit {
            path: path.as_str().to_string(),
        });
    }
    let replace_all = decode_optional_bool(args, "replace_all")?.unwrap_or(false);
    Ok(SingleFileEdit {
        path,
        old,
        new,
        replace_all,
    })
}

fn decode_fork_boot_mode_strict(val: &Value, child: &str) -> Result<ForkBootMode, ModelVisibleToolError> {
    let obj = val
        .as_object()
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: "fork \"boot_mode\" must be a JSON object".to_string(),
        })?;
    let mode = decode_required_string(obj, "mode", true)?;
    match mode.as_str() {
        "cached_clone" => {
            ensure_only_allowed_keys(obj, ExoChannel::Fork, &["mode", "boot_trim_script"])?;
            let boot_trim_script = decode_optional_string(obj, "boot_trim_script", true)?;
            if let Some(script) = &boot_trim_script {
                crate::schema::wire_codec::validate_boot_trim(child, script)?;
            }
            Ok(ForkBootMode::CachedClone { boot_trim_script })
        }
        "doorway_fresh" => {
            ensure_only_allowed_keys(obj, ExoChannel::Fork, &["mode"])?;
            Ok(ForkBootMode::DoorwayFresh)
        }
        other => Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("unknown fork boot_mode {other:?}; expected cached_clone or doorway_fresh"),
        }),
    }
}

fn decode_owned_path_list(arr: &[Value], field: &str) -> Result<BTreeSet<WorkspaceRelPath>, ModelVisibleToolError> {
    arr.iter().map(|item| decode_rel_path_value(item, field)).collect()
}

fn decode_owned_paths_strict(val: &Value) -> Result<OwnedPathSet, ModelVisibleToolError> {
    match val {
        Value::String(s) if s == "*" => Ok(OwnedPathSet::Unrestricted),
        Value::Array(arr) => {
            let paths = decode_owned_path_list(arr, "owned_paths[]")?;
            Ok(if paths.iter().any(|path| matches!(path.as_str(), "." | "*")) {
                OwnedPathSet::Unrestricted
            } else {
                OwnedPathSet::Prefixes(paths)
            })
        }
        Value::Object(obj) => {
            let kind = decode_required_string(obj, "kind", true)?;
            match kind.as_str() {
                "unrestricted" => {
                    ensure_only_allowed_keys(obj, ExoChannel::Fork, &["kind"])?;
                    Ok(OwnedPathSet::Unrestricted)
                }
                "prefixes" => {
                    ensure_only_allowed_keys(obj, ExoChannel::Fork, &["kind", "paths"])?;
                    let paths_val =
                        obj.get("paths")
                            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                                detail: "owned_paths kind=\"prefixes\" requires \"paths\" array".to_string(),
                            })?;
                    let arr = paths_val
                        .as_array()
                        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                            detail: "owned_paths \"paths\" must be a JSON array".to_string(),
                        })?;
                    let paths = decode_owned_path_list(arr, "owned_paths.paths[]")?;
                    if paths.iter().any(|path| path.as_str() == "*") {
                        return Err(ModelVisibleToolError::InvalidToolJson {
                            detail: "owned_paths.paths[] cannot contain wildcard `*`; request unrestricted ownership explicitly".into(),
                        });
                    }
                    Ok(OwnedPathSet::Prefixes(paths))
                }
                other => Err(ModelVisibleToolError::InvalidToolJson {
                    detail: format!("unknown owned_paths kind {other:?}; expected unrestricted or prefixes"),
                }),
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
            Err(ModelVisibleToolError::InvalidToolJson {
                detail: "fork \"owned_paths\" must be a path array, \"*\", or {\"kind\":...} object"
                    .to_string(),
            })
        }
    }
}

pub(super) fn decode_subtask_strict(args: &Map<String, Value>) -> Result<SubtaskSpec, ModelVisibleToolError> {
    ensure_only_allowed_keys(
        args,
        ExoChannel::Fork,
        &["name", "role_stance", "boot_mode", "owned_paths", "contract"],
    )?;
    let name_val = args
        .get("name")
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: "missing required field \"name\" in fork subtask".to_string(),
        })?;
    let actor = decode_actor_id_value(name_val, "subtask.name")?;
    let raw_stance = decode_required_string(args, "role_stance", true)?;
    let role_stance =
        ExoRoleStance::from_label(&raw_stance).ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("invalid fork subtask role_stance {raw_stance:?}"),
        })?;
    let boot_mode = match args.get("boot_mode") {
        None | Some(Value::Null) => ForkBootMode::DoorwayFresh,
        Some(v) => decode_fork_boot_mode_strict(v, actor.as_str())?,
    };
    let owned_paths = match args.get("owned_paths") {
        None | Some(Value::Null) => OwnedPathSet::Unrestricted,
        Some(v) => decode_owned_paths_strict(v)?,
    };
    let contract = decode_required_string(args, "contract", true)?;
    Ok(SubtaskSpec {
        name: actor.into(),
        role_stance,
        boot_mode,
        owned_paths,
        contract,
        effort: None,
    })
}
