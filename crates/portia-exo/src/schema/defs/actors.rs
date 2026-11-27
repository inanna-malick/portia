use super::*;

impl ExoToolSpec for ForkRequest {
    const CHANNEL: ExoChannel = ExoChannel::Fork;
    const DESCRIPTION: &'static str = "Spawn parallel jj-isolated subagents on disjoint owned_paths.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "subtasks",
                    true,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: subtask_object_schema(),
                        min_items: Some(1),
                        max_items: None,
                        description: Some("Non-empty batch of subagent subtasks.".to_string()),
                    }),
                ),
                prop(
                    "kind",
                    false,
                    enum_string_schema(&["subtasks", "helper", "speculative"], "Fork topology kind."),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Recursive jj subagent fork.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["subtasks", "kind"])?;
        let kind = match decode_optional_string(args, "kind", true)? {
            None => ExoForkKind::Subtasks,
            Some(raw) => match raw.as_str() {
                "subtasks" => ExoForkKind::Subtasks,
                "helper" => ExoForkKind::Helper,
                "speculative" => ExoForkKind::Speculative,
                other => {
                    return Err(ModelVisibleToolError::InvalidToolJson {
                        detail: format!("unknown fork kind {other:?}"),
                    });
                }
            },
        };
        let sub_val = args
            .get("subtasks")
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "missing required field \"subtasks\" in fork".to_string(),
            })?;
        let arr = sub_val
            .as_array()
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "fork \"subtasks\" must be a JSON array".to_string(),
            })?;
        let mut subtasks_vec = Vec::with_capacity(arr.len());
        let mut seen_names = BTreeSet::new();
        for item in arr {
            let obj = item
                .as_object()
                .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                    detail: "each item in fork \"subtasks\" must be a JSON object".to_string(),
                })?;
            let sub = decode_subtask_strict(obj)?;
            if !seen_names.insert(sub.name.clone()) {
                return Err(ModelVisibleToolError::InvalidToolJson {
                    detail: format!("duplicate subtask name {:?} in fork", sub.name),
                });
            }
            subtasks_vec.push(sub);
        }
        let subtasks =
            NonEmptyVec::try_new(subtasks_vec).map_err(|_| ModelVisibleToolError::InvalidToolJson {
                detail: "fork \"subtasks\" must contain at least one subtask".to_string(),
            })?;
        Ok(Self { kind, subtasks })
    }
}

impl ExoToolSpec for MsgSubagentRequest {
    const CHANNEL: ExoChannel = ExoChannel::MsgSubagent;
    const DESCRIPTION: &'static str = "Send directive and optional path grants to active subagents.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "to",
                    true,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: actor_id_schema("Target subagent ActorId."),
                        min_items: Some(1),
                        max_items: None,
                        description: Some("Target subagents.".to_string()),
                    }),
                ),
                prop("directive", true, nonempty_string_schema("Supervisor directive.")),
                prop(
                    "grant_paths",
                    false,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: rel_path_schema("Granted path prefix."),
                        min_items: None,
                        max_items: None,
                        description: Some("Optional additional path grants.".to_string()),
                    }),
                ),
            ],
            min_properties: 2,
            additional_properties: false,
            description: Some("Supervisor -> subagent mailbox message.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["to", "directive", "grant_paths"])?;
        let to_val = args
            .get("to")
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "missing required field \"to\" in msg_subagent".to_string(),
            })?;
        let arr = to_val
            .as_array()
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "msg_subagent \"to\" must be a JSON array".to_string(),
            })?;
        let mut targets = Vec::with_capacity(arr.len());
        for item in arr {
            targets.push(decode_actor_id_value(item, "msg_subagent.to[]")?);
        }
        let to = NonEmptyVec::try_new(targets).map_err(|_| ModelVisibleToolError::InvalidToolJson {
            detail: "msg_subagent \"to\" must contain at least one ActorId".to_string(),
        })?;
        let directive = decode_required_string(args, "directive", true)?;
        let grant_paths = match args.get("grant_paths") {
            None | Some(Value::Null) => Vec::new(),
            Some(val) => {
                let g_arr = val
                    .as_array()
                    .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                        detail: "msg_subagent \"grant_paths\" must be a JSON array".to_string(),
                    })?;
                let mut paths = Vec::with_capacity(g_arr.len());
                for item in g_arr {
                    paths.push(decode_rel_path_value(item, "grant_paths[]")?);
                }
                paths
            }
        };
        Ok(Self {
            to,
            directive,
            grant_paths,
        })
    }
}

impl ExoToolSpec for MsgParentRequest {
    const CHANNEL: ExoChannel = ExoChannel::MsgParent;
    const DESCRIPTION: &'static str =
        "Request shared component, contract clarification, or rebase from supervisor.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "intent",
                    true,
                    nonempty_string_schema("Message intent or request to supervisor."),
                ),
                prop("symbol", false, nonempty_string_schema("Target symbol name.")),
                prop("sig", false, nonempty_string_schema("Proposed type signature.")),
                prop(
                    "blocking",
                    false,
                    bool_schema("Suspend subagent until supervisor replies."),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Subagent -> supervisor mailbox message.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["intent", "symbol", "sig", "blocking"])?;
        let intent = decode_required_string(args, "intent", true)?;
        let symbol = decode_optional_string(args, "symbol", true)?;
        let sig = decode_optional_string(args, "sig", true)?;
        let blocking = decode_optional_bool(args, "blocking")?.unwrap_or(false);
        Ok(Self {
            intent,
            symbol,
            sig,
            blocking,
        })
    }
}

impl ExoToolSpec for EscalateRequest {
    const CHANNEL: ExoChannel = ExoChannel::Escalate;
    const DESCRIPTION: &'static str = "Stop and report mutually contradictory specification constraints.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "blocker",
                    true,
                    nonempty_string_schema("Contradiction or external blocker summary."),
                ),
                prop(
                    "options",
                    true,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: nonempty_string_schema("Actionable resolution option."),
                        min_items: Some(1),
                        max_items: None,
                        description: Some("Non-empty resolution options.".to_string()),
                    }),
                ),
            ],
            min_properties: 2,
            additional_properties: false,
            description: Some("Escalation report.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["blocker", "options"])?;
        let blocker = decode_required_string(args, "blocker", true)?;
        let opts_val = args
            .get("options")
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "missing required field \"options\" in escalate".to_string(),
            })?;
        let arr = opts_val
            .as_array()
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "escalate \"options\" must be a JSON array".to_string(),
            })?;
        let mut opts = Vec::with_capacity(arr.len());
        for item in arr {
            opts.push(decode_string_value(item, "options[]", true)?);
        }
        let options = NonEmptyVec::try_new(opts).map_err(|_| ModelVisibleToolError::InvalidToolJson {
            detail: "escalate \"options\" must contain at least one option".to_string(),
        })?;
        Ok(Self { blocker, options })
    }
}

impl ExoToolSpec for RespondRequest {
    const CHANNEL: ExoChannel = ExoChannel::Respond;
    const DESCRIPTION: &'static str = "Deliver final verified summary after green pytest or commit.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "summary",
                    true,
                    nonempty_string_schema("Final verified resolution summary."),
                ),
                prop(
                    "changed_paths",
                    false,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: rel_path_schema("Modified workspace file path."),
                        min_items: None,
                        max_items: None,
                        description: Some("Optional list of modified tracked paths.".to_string()),
                    }),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Final verified user response.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["summary", "changed_paths"])?;
        let summary = decode_required_string(args, "summary", true)?;
        let changed_paths = match args.get("changed_paths") {
            None | Some(Value::Null) => Vec::new(),
            Some(val) => {
                let arr = val
                    .as_array()
                    .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                        detail: "respond \"changed_paths\" must be a JSON array".to_string(),
                    })?;
                let mut paths = Vec::with_capacity(arr.len());
                for item in arr {
                    paths.push(decode_rel_path_value(item, "changed_paths[]")?);
                }
                paths
            }
        };
        Ok(Self {
            summary,
            changed_paths,
        })
    }
}

/// Return the canonical [`ToolSchemaDef`] for `channel`.
#[must_use]
pub fn exo_tool_schema(channel: ExoChannel) -> ToolSchemaDef {
    match channel {
        ExoChannel::Read => ReadRequest::schema_def(),
        ExoChannel::Rg => RgRequest::schema_def(),
        ExoChannel::Edit => EditRequest::schema_def(),
        ExoChannel::Bash => BashRequest::schema_def(),
        ExoChannel::Python => PythonRequest::schema_def(),
        ExoChannel::Fold => FoldRequest::schema_def(),
        ExoChannel::Commit => CommitRequest::schema_def(),
        ExoChannel::Rewind => RewindRequest::schema_def(),
        ExoChannel::Fork => ForkRequest::schema_def(),
        ExoChannel::MsgSubagent => MsgSubagentRequest::schema_def(),
        ExoChannel::MsgParent => MsgParentRequest::schema_def(),
        ExoChannel::Escalate => EscalateRequest::schema_def(),
        ExoChannel::Respond => RespondRequest::schema_def(),
    }
}

/// Return all `13` `ExoChannel` tool schema definitions in deterministic [`ExoChannel::ALL`] order.
#[must_use]
pub fn all_exo_tool_schemas() -> [ToolSchemaDef; 13] {
    ExoChannel::ALL.map(exo_tool_schema)
}
