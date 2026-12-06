use super::{
    files::{fence_width, fenced_body},
    *,
};
use portia_core::{exo::ExoForkKind, ExoRoleStance};
use std::collections::BTreeSet;

pub struct MarkdownSectionCodec;
pub struct FluentFoldCodec;
pub struct LegacyCompatFoldCodec;

const FORK: ExoChannel = ExoChannel::Fork;

fn kind_key(kind: ExoForkKind) -> &'static str {
    match kind {
        ExoForkKind::Subtasks => "subtasks",
        ExoForkKind::Helper => "helper",
        ExoForkKind::Speculative => "speculative",
    }
}

impl WireFormatCodec<ForkRequest> for MarkdownSectionCodec {
    native_surface!(
        ForkRequest,
        WireCodecAst::MarkdownSection(SectionHeaderSpec {
            required_attrs: ["name", "role_stance", "boot_mode", "owned_paths"]
                .map(String::from)
                .to_vec(),
            optional_attrs: vec!["boot_trim_script".into()],
            max_sections: NonZeroUsize::MAX,
        }),
        "# fork: kind ↵ ## name | role | boot | ownership ↵ ~~~ ↵ contract ↵ ~~~"
    );

    fn encode_wire(req: &ForkRequest) -> WireResult<String> {
        let mut names = BTreeSet::new();
        let mut out = format!("# fork: {}", kind_key(req.kind));
        for sub in req.subtasks.as_slice() {
            ActorId::new(&sub.name).map_err(|err| invalid(FORK, err))?;
            if !names.insert(&sub.name) {
                return Err(invalid(FORK, "duplicate subtask name"));
            }
            let (boot, script) = match &sub.boot_mode {
                ForkBootMode::DoorwayFresh => ("doorway_fresh", None),
                ForkBootMode::CachedClone { boot_trim_script } => {
                    ("cached_clone", boot_trim_script.as_deref())
                }
            };
            let ownership = match sub.owned_paths {
                OwnedPathSet::Unrestricted => "unrestricted",
                OwnedPathSet::Prefixes(_) => "prefixes",
            };
            out.push_str(&format!(
                "\n## {} | {} | {boot} | {ownership}\n",
                sub.name,
                sub.role_stance.as_str()
            ));
            if let Some(value) = script {
                validate_boot_trim(&sub.name, value)?;
                out.push_str(&format!(
                    "# boot_trim_script: {}\n",
                    field(text(FORK, value)?)
                ));
            }
            if let OwnedPathSet::Prefixes(paths) = &sub.owned_paths {
                for path in paths {
                    out.push_str(&format!("# owned_path: {}\n", quote_path(path)));
                }
            }
            let contract = text(FORK, &sub.contract)?;
            let fence = "~".repeat(fence_width(3, b"~", [contract]));
            out.push_str(&format!("{fence}\n{contract}\n{fence}"));
        }
        Ok(out)
    }

    fn decode_wire(mut raw: &str) -> WireResult<ForkRequest> {
        let kind = match take_line(FORK, &mut raw)? {
            "# fork: subtasks" => ExoForkKind::Subtasks,
            "# fork: helper" => ExoForkKind::Helper,
            "# fork: speculative" => ExoForkKind::Speculative,
            other => return Err(invalid(FORK, format!("invalid fork header {other:?}"))),
        };
        let mut subtasks = Vec::new();
        let mut names = BTreeSet::new();
        while !raw.is_empty() {
            let head = take_line(FORK, &mut raw)?
                .strip_prefix("## ")
                .ok_or_else(|| invalid(FORK, "expected ## subtask header"))?;
            let parts: Vec<_> = head.splitn(4, " | ").collect();
            let [name, role, boot, ownership] = parts.as_slice() else {
                return Err(invalid(FORK, "missing subtask attribute"));
            };
            let name: String = ActorId::new(*name)
                .map_err(|err| invalid(FORK, err))?
                .into();
            if !names.insert(name.clone()) {
                return Err(invalid(FORK, "duplicate subtask name"));
            }
            let role_stance = ExoRoleStance::ALL
                .into_iter()
                .find(|stance| stance.as_str() == *role)
                .ok_or_else(|| invalid(FORK, "invalid role stance"))?;
            let boot_mode = match *boot {
                "doorway_fresh" => ForkBootMode::DoorwayFresh,
                "cached_clone" => ForkBootMode::CachedClone {
                    boot_trim_script: take_attr(&mut raw, "# boot_trim_script: ")?
                        .map(|value| {
                            let script = unfield(FORK, value)?;
                            validate_boot_trim(&name, &script)?;
                            Ok::<_, ModelVisibleToolError>(script)
                        })
                        .transpose()?,
                },
                other => return Err(invalid(FORK, format!("invalid boot mode {other:?}"))),
            };
            let owned_paths = match *ownership {
                "unrestricted" => OwnedPathSet::Unrestricted,
                "prefixes" => {
                    let mut paths = BTreeSet::new();
                    while let Some(value) = take_attr(&mut raw, "# owned_path: ")? {
                        if !paths.insert(path_field(FORK, value)?) {
                            return Err(invalid(FORK, "duplicate owned path"));
                        }
                    }
                    OwnedPathSet::Prefixes(paths)
                }
                other => return Err(invalid(FORK, format!("invalid ownership {other:?}"))),
            };
            let fence = take_line(FORK, &mut raw)?;
            if fence.len() < 3 || !fence.bytes().all(|byte| byte == b'~') {
                return Err(invalid(FORK, "invalid contract fence"));
            }
            let contract = text(FORK, fenced_body(FORK, &mut raw, fence, &[])?)?.into();
            subtasks.push(SubtaskSpec {
                name,
                role_stance,
                boot_mode,
                owned_paths,
                contract,
                effort: None,
            });
        }
        Ok(ForkRequest {
            kind,
            subtasks: nonempty(FORK, subtasks)?,
        })
    }
}

fn take_attr<'a>(raw: &mut &'a str, prefix: &str) -> WireResult<Option<&'a str>> {
    let Some(mut tail) = raw.strip_prefix(prefix) else {
        return Ok(None);
    };
    let value = text(FORK, take_line(FORK, &mut tail)?)?;
    *raw = tail;
    Ok(Some(value))
}

impl WireFormatCodec<FoldRequest> for FluentFoldCodec {
    native_surface!(
        FoldRequest,
        WireCodecAst::FluentChain(FluentChainSpec {
            receiver_ident: "ctx".into(),
            terminal_call: "build".into(),
        }),
        "ctx.keep_goal().…build()"
    );

    fn encode_wire(req: &FoldRequest) -> WireResult<String> {
        validate_fold_script(&req.script)?;
        Ok(req.script.clone())
    }

    fn decode_wire(raw: &str) -> WireResult<FoldRequest> {
        let script = without_fold_hud(raw);
        validate_fold_script(script)?;
        Ok(FoldRequest {
            script: script.into(),
        })
    }
}

pub(in crate::schema) fn validate_boot_trim(child: &str, script: &str) -> WireResult<()> {
    validate_fold_script(script).map_err(|error| {
        if let ModelVisibleToolError::InvalidFoldScript { detail } = error {
            ModelVisibleToolError::InvalidFoldScript {
                detail: format!("invalid boot_trim_script for {child:?}: {detail}"),
            }
        } else {
            error
        }
    })
}

fn validate_fold_script(raw: &str) -> WireResult<()> {
    use llguidance::{api::TopLevelGrammar, toktrie::ApproximateTokEnv, Matcher, ParserFactory};
    crate::parse_fold_program(raw)?;
    static FOLD: std::sync::OnceLock<(Matcher, u32)> = std::sync::OnceLock::new();
    let (matcher, eos) = FOLD.get_or_init(|| {
        let bytes = ApproximateTokEnv::single_byte_env();
        let grammar = crate::schema::compile_fold_fluent_lark();
        let parser = ParserFactory::new_simple(&bytes).and_then(|mut factory| {
            factory
                .quiet()
                .create_parser(TopLevelGrammar::from_lark(grammar.lark_source))
        });
        (Matcher::new(parser), bytes.eos_token())
    });
    let tokens: Vec<_> = raw.bytes().map(u32::from).chain([*eos]).collect();
    let accepted = matcher
        .clone()
        .validate_tokens(&tokens)
        .map_err(|err| invalid(ExoChannel::Fold, err))?;
    if accepted != tokens.len() {
        return Err(ModelVisibleToolError::InvalidFoldScript {
            detail: format!("unexpected input at byte {accepted} in fluent Fold payload"),
        });
    }
    Ok(())
}

fn without_fold_hud(raw: &str) -> &str {
    use crate::schema::lark_algebra::fold_hud_pattern;
    static PREFIX: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(&format!(
            r"\A(?:[ \t\r\n]|#[^\x00\n]*\n)*{}(?:\r?\n)?",
            fold_hud_pattern()
        ))
        .expect("static Fold HUD grammar")
    });
    PREFIX.find(raw).map_or(raw, |prefix| &raw[prefix.end()..])
}

impl WireFormatCodec<FoldRequest> for LegacyCompatFoldCodec {
    fn wire_ast() -> WireCodecAst {
        FluentFoldCodec::wire_ast()
    }
    fn compile_grammar() -> Result<GrammarCartridgeSpec, HarnessInternalError> {
        FluentFoldCodec::compile_grammar()
    }
    fn render_synopsis(channel: ExoChannel, description: &'static str) -> String {
        FluentFoldCodec::render_synopsis(channel, description)
    }
    fn encode_wire(req: &FoldRequest) -> WireResult<String> {
        FluentFoldCodec::encode_wire(req)
    }
    fn decode_wire(raw: &str) -> WireResult<FoldRequest> {
        let body = without_fold_hud(raw);
        let mut wrapper = body;
        if body.len() != raw.len() {
            wrapper = wrapper.trim_start_matches([' ', '\t', '\r', '\n']);
            while let Some((_, rest)) = wrapper
                .strip_prefix('#')
                .and_then(|line| line.split_once('\n'))
            {
                wrapper = rest.trim_start_matches([' ', '\t', '\r', '\n']);
            }
        }
        if wrapper.trim_start().starts_with('{') {
            if raw.contains('\0') {
                return Err(invalid(ExoChannel::Fold, "NUL in Fold payload"));
            }
            let req = JsonObjectCodec::<FoldRequest>::decode_wire(wrapper)?;
            FluentFoldCodec::decode_wire(&req.script)
        } else {
            FluentFoldCodec::decode_wire(raw)
        }
    }
}
