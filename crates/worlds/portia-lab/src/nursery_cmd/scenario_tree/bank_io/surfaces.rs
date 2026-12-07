//! Immutable language-specific bank surfaces and resumable, public-input-only Luna authoring.
use super::{
    register::{applicable_edits, distinct_body, register, same_commission},
    *,
};
use crate::synth_user::{ChatCompletionRequest, ChatMessage, DEFAULT_CODEX_LUNA_MODEL};
use anyhow::{anyhow, ensure};
use portia_nursery::procedural_sql::{PersonaCard, SqlPromptLexemeScanner};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const PROTOCOL: &str = "sql-localized-commission-v2";

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoredPromptSurface {
    Canonical,
    Luna,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LunaSeal {
    protocol: String,
    /// Each key is the digest of the complete request and the verbatim returned JSON.
    batches: BTreeMap<String, BatchTranscript>,
    /// A commission can appear in several physical worlds. One accepted response is authoritative.
    accepted: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct BatchTranscript {
    request: ChatCompletionRequest,
    raw_response: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    id: String,
    utterance: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answers {
    answers: Vec<Answer>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Commission {
    language: ScenarioLanguage,
    persona: PersonaCard,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    address_form: Option<portia_nursery::procedural_sql::AddressForm>,
    canonical: String,
    equivalent_bodies: Vec<String>,
    allowed_edits: BTreeMap<usize, Vec<(String, Vec<String>)>>,
}

impl Commission {
    fn id(&self) -> Result<String> {
        digest(&(
            PROTOCOL,
            DEFAULT_CODEX_LUNA_MODEL,
            self.language,
            self.persona,
            &self.canonical,
            &self.equivalent_bodies,
        ))
    }

    fn from_node(tree: &ScenarioBranchTree, node: &ScenarioBranchNode) -> Result<Self> {
        let address_form = node.public_commission_source.as_ref().and_then(|s| s.address_form);
        ensure!(address_form.is_none_or(|a| a == node.persona().address_form()), "commission address conflicts with its persona");
        let mut basis = node.clone();
        basis.restore_public_commission_source();
        let alternatives =
            portia_nursery::procedural_sql::prompts::operational_commission_variants(
                &tree.world,
                &basis,
                address_form,
            )?;
        ensure!(
            alternatives.first() == Some(&basis.user_prompt),
            "missing original localized commissioning source"
        );
        let canonical = node
            .canonical_spec
            .clone()
            .context("missing authored canonical spec")?;
        ensure!(
            alternatives.contains(&canonical),
            "canonical spec outside authored alternatives"
        );
        let basis_record = node
            .public_commission_source
            .as_ref()
            .context("missing commission source")?;
        ensure!(
            basis_record.available_bodies == alternatives.len()
                && alternatives.get(basis_record.canonical_body) == Some(&canonical),
            "mismatched canonical body inventory"
        );
        // The immutable source authenticates the intended task. Only the six
        // persona-inflected alternatives are candidates for a fresh addressed body.
        let alternatives = if address_form.is_some() { alternatives[1..].to_vec() } else { alternatives };
        let allowed_edits: BTreeMap<usize, Vec<(String, Vec<String>)>> = alternatives
            .iter()
            .enumerate()
            .map(|(n, form)| {
                (
                    n,
                    applicable_edits(form, node.language(), address_form)
                        .into_iter()
                        .map(|(phrase, replacements)| {
                            (
                                phrase.to_owned(),
                                replacements.into_iter().map(str::to_owned).collect(),
                            )
                        })
                        .collect(),
                )
            })
            .collect();
        ensure!(
            allowed_edits
                .values()
                .any(|edits: &Vec<(String, Vec<String>)>| !edits.is_empty()),
            "no applicable substantive body edits for tree {} node {}",
            tree.tree_id,
            node.node_id()
        );
        Ok(Self {
            language: node.language(),
            persona: node.persona(),
            address_form,
            canonical,
            equivalent_bodies: alternatives,
            allowed_edits,
        })
    }
}

/// A counterbalanced public presentation treatment allocated at design time. The
/// independent standard replicate and the *pair* of external cases are sampling
/// coordinates. Neither the answer, policy, SQLite contents nor channel selects it.
pub(super) fn public_treatment(tree: &ScenarioBranchTree) -> Option<usize> {
    use portia_nursery::procedural_sql::{ArcTemplate, OperationalWorldPurpose};
    let world = tree.world.operational();
    if tree.nodes.iter().any(|n| {
        n.scenario.observation_fork.is_some()
    }) {
        return None;
    }
    let (size, index) = match world.purpose {
        OperationalWorldPurpose::Standard => (12, tree.source_episode_index() / ArcTemplate::REPORTED.len()),
        // Each dataset's Catalog A/B, Timing A/B, Edit A/B share a treatment.
        OperationalWorldPurpose::Transfer => (6, tree.source_episode_index() / 2),
        _ => return None,
    };
    let mut treatments: Vec<usize> = (0..size).collect();
    treatments.sort_by_key(|i| {
        Sha256::digest(format!("portia-public-commission-treatment-v1/{size}/{i}").as_bytes())
    });
    treatments.get(index).copied()
}

/// Equal public prefixes may precede different hidden physical results. The choice
/// of body and the entire editable inventory must also be identical at that cursor.
pub(in crate::nursery_cmd::scenario_tree) fn public_prefixes(
    tree: &ScenarioBranchTree, stored_canonical: Option<&BTreeMap<usize, String>>,
) -> Result<BTreeMap<usize, String>> {
    let mut prefixes = BTreeMap::new();
    let treatment = public_treatment(tree);
    for node in &tree.nodes {
        let prompt = if let Some(basis) = &node.public_commission_source {
            ensure!(
                basis.treatment == treatment,
                "commission has the wrong public treatment"
            );
            &basis.prompt
        } else if let Some(canonical) = stored_canonical {
            canonical.get(&node.node_id()).context("missing original public commission")?
        } else {
            &node.user_prompt
        };
        let parent = node.parent_node_id().map(|p| prefixes.get(&p).context("missing parent prefix")).transpose()?;
        let prefix = digest(&(parent, node.language(), treatment, prompt))?;
        prefixes.insert(node.node_id(), prefix);
    }
    Ok(prefixes)
}

pub fn check_public_prefixes(trees: &[ScenarioBranchTree]) -> Result<()> {
    let mut seen = BTreeMap::<String, String>::new();
    for tree in trees {
        let prefixes = public_prefixes(tree, None)?;
        for node in &tree.nodes {
            let request = Commission::from_node(tree, node)?.id()?;
            if let Some(previous) = seen.insert(prefixes[&node.node_id()].clone(), request.clone()) {
                ensure!(
                    previous == request,
                    "two identical public prefixes disagree on their commissioning options"
                );
            }
        }
    }
    Ok(())
}

/// Historical unsealed rewrites can have a valid content hash but different prose
/// for the same calibration intervention. Reject that bank without changing its bytes.
pub(super) fn check_calibration_rewrites(bank: &NurseryScenarioBankJson) -> Result<()> {
    if bank.partition != WorldPartition::CalibrationTrain || bank.rewriter_model.is_none() || bank.luna_seal.is_some() {
        return Ok(());
    }
    let mut issued = BTreeMap::new();
    for tree in &bank.trees {
        let canonical = bank.canonical_intents_by_tree.get(&tree.tree_id).context("missing original calibration commissions")?;
        let prefixes = public_prefixes(tree, Some(canonical))?;
        for node in &tree.nodes {
            if let Some(previous) = issued.insert(prefixes[&node.node_id()].clone(), &node.user_prompt) {
                ensure!(previous == &node.user_prompt, "matched calibration commissions have different stored utterances in {} at node {}", tree.tree_id, node.node_id());
            }
        }
    }
    Ok(())
}

fn digest(value: &impl Serialize) -> Result<String> {
    let mut hash = Sha256::new();
    serde_json::to_writer(&mut hash, value)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Choose register from the public session opening. Matched physical worlds with the
/// same opening keep the same persona, including when the evidence later diverges.
pub fn author_personas(
    trees: &mut [ScenarioBranchTree],
) -> Result<()> {
    for tree in trees {
        let treatment = public_treatment(tree);
        let mut personas = BTreeMap::new();
        for node in &mut tree.nodes {
            node.restore_public_commission_source();
            let original = node.user_prompt.clone();
            let lang = node.language();
            let rank = if let Some(parent) = node.parent_node_id() {
                *personas.get(&parent).context("missing parent persona")?
            } else {
                treatment.unwrap_or_else(|| usize::from(Sha256::digest(original.as_bytes())[0]))
            };
            personas.insert(node.node_id(), rank);
            let compatible: Vec<_> = PersonaCard::ALL
                .into_iter()
                .filter(|c| c.is_compatible_with_language(lang))
                .collect();
            let card = compatible[rank % compatible.len()];
            use portia_nursery::procedural_sql::{DbProjectionOp, ScenarioLanguage::*};
            let address_form = (!tree.channel.is_subagent()
                && node.scenario.calibration_exercise.is_none()
                && matches!(tree.world.causal_state().projection, DbProjectionOp::Rollup { .. })
                && matches!(lang, Spanish | Russian | German | French)).then(|| card.address_form());
            let variants =
                portia_nursery::procedural_sql::prompts::operational_commission_variants(
                    &tree.world,
                    node,
                    address_form,
                ).with_context(|| format!(
                    "authoring tree {} seed {} projection {:?} node {} {:?}/{:?} in {:?}",
                    tree.tree_id, tree.world.seed(), tree.world.causal_state().projection,
                    node.node_id(), node.scenario.beat, node.scenario.calibration_exercise, lang,
                ))?;
            ensure!(
                variants.first() == Some(&original) && variants.len() >= 6,
                "incomplete canonical variants in tree {} node {}",
                tree.tree_id,
                node.node_id()
            );
            for (index, candidate) in variants.iter().enumerate() {
                validate_rewritten_utterance(&tree.world, node, candidate)
                    .and_then(|()| {
                        SqlPromptLexemeScanner::verify_authored_surface_values(&original, candidate)
                            .map_err(anyhow::Error::msg)
                    })
                    .with_context(|| {
                        format!(
                            "authored variant {index} in tree {} node {}",
                            tree.tree_id,
                            node.node_id()
                        )
                    })?;
            }
            let index = if tree.channel.is_subagent() || treatment.is_some() || address_form.is_some() {
                1 + rank % (variants.len() - 1)
            } else {
                rank % variants.len()
            };
            node.public_commission_source = Some(
                portia_nursery::procedural_sql::tree::PublicCommissionSource {
                    prompt: original,
                    task_spec: node.canonical_spec.take(),
                    treatment,
                    address_form,
                    available_bodies: variants.len(),
                    canonical_body: index,
                },
            );
            if !tree.channel.is_subagent() {
                node.session.actor.persona = card;
            }
            node.user_prompt.clone_from(&variants[index]);
            node.canonical_spec = Some(node.user_prompt.clone());
        }
    }
    Ok(())
}

fn validate_pair(
    tree: &ScenarioBranchTree,
    node: &ScenarioBranchNode,
    canonical: &str,
    natural: &str,
) -> Result<()> {
    let commission = Commission::from_node(tree, node)?;
    ensure!(
        commission.canonical == canonical,
        "different canonical commission"
    );
    ensure!(commission.equivalent_bodies.iter().all(|v| distinct_body(v,natural,node.language(),commission.address_form)),
        "Luna must author a body beyond copying an existing body or changing its greeting or punctuation");
    let matched = commission
        .equivalent_bodies
        .iter()
        .find(|v| same_commission(v, natural, node.language(), commission.address_form))
        .context("commission scope, polarity, facts or semantic operators changed")?;
    for s in [canonical, natural] {
        validate_rewritten_utterance(&tree.world, node, s)?;
    }
    let inventory = tree.world.identifier_inventory();
    SqlPromptLexemeScanner::verify_visible_value_spellings(
        inventory
            .slugs_lower
            .iter()
            .chain(&inventory.temporal_values_lower),
        matched,
        natural,
    )
    .map_err(anyhow::Error::msg)?;
    SqlPromptLexemeScanner::verify_surface_literals(&node.prompt_contract, matched, natural)
        .map_err(anyhow::Error::msg)?;
    Ok(())
}

fn batch_request(
    inputs: &BTreeMap<String, Commission>,
    feedback: &str,
) -> Result<ChatCompletionRequest> {
    let languages: BTreeSet<_> = inputs.values().map(|r| (r.language, r.address_form)).collect();
    let mut rules = BTreeMap::new();
    for (lang, address) in languages {
        let r = register(lang, address);
        let key = match address {
            None => lang.iso_code().to_owned(),
            Some(form) => format!("{}_{form:?}", lang.iso_code()).to_lowercase(),
        };
        rules.insert(key, serde_json::json!({"openings":r.openings,"closings":r.closings,"equivalent_phrases":r.equivalents}));
    }
    let system = format!("You are authoring colleague requests for a multilingual SQL task corpus. Reply with one JSON answer for every supplied id. Write in its language and persona. Each input includes approved alternative ways to express the same task. Pick one of its equivalent_bodies and rewrite it at one or more of the allowed_edits shown for that zero-based body index. Outside those exact replacements, reproduce the body precisely. Preserve case for all names. Select edits that are grammatical in context and match the persona. A different choice of body helps the phrasing vary. Copying any supplied body or changing only greetings or punctuation will be rejected. You may also replace or remove its opening and use an optional closing from the local register. Preserve the order of the other clauses and all source names, spelling, numbers, punctuation within clauses, cited evidence, units, scope, conditions and authority. Never invent information. Each utterance must differ from its source. The register is {}. {feedback}", serde_json::to_string(&rules)?);
    Ok(ChatCompletionRequest {
        model: DEFAULT_CODEX_LUNA_MODEL.to_owned(),
        messages: vec![
            ChatMessage::system(system),
            ChatMessage::user(serde_json::to_string(inputs)?),
        ],
        temperature: None,
        max_completion_tokens: 8192,
    })
}

fn schema() -> serde_json::Value {
    serde_json::json!({"type":"object","additionalProperties":false,"required":["answers"],"properties":{
        "answers":{"type":"array","items":{"type":"object","additionalProperties":false,"required":["id","utterance"],"properties":{
            "id":{"type":"string"},"utterance":{"type":"string"}}}}}})
}

fn batch_answers(batch: &BatchTranscript) -> Result<BTreeMap<String, String>> {
    let mut raw_json = serde_json::Deserializer::from_str(batch.raw_response.trim());
    let raw: serde_json::Value =
        portia_core::exo::tml_v0::deserialize_strict_json_value(&mut raw_json)?;
    raw_json.end()?;
    let answers: Answers = serde_json::from_value(raw)?;
    let mut outputs = BTreeMap::new();
    for response in answers.answers {
        ensure!(
            outputs.insert(response.id, response.utterance).is_none(),
            "duplicate Luna response ID"
        );
    }
    let inputs: BTreeMap<String, Commission> = serde_json::from_str(
        &batch
            .request
            .messages
            .last()
            .context("missing commission inputs")?
            .content,
    )?;
    ensure!(
        inputs.keys().eq(outputs.keys()),
        "Luna response does not cover the complete submitted batch"
    );
    let mut answers_by_commission = BTreeMap::new();
    for (id, commission) in inputs {
        let semantic_id = commission.id()?;
        // Earlier authenticated requests included the revision of their editing aids
        // in this ID. The transcript fingerprint still covers those instructions.
        ensure!(
            semantic_id == id || digest(&(PROTOCOL, DEFAULT_CODEX_LUNA_MODEL, &commission))? == id,
            "stale Luna request digest"
        );
        ensure!(
            answers_by_commission
                .insert(
                    semantic_id,
                    outputs.remove(&id).context("missing Luna answer")?
                )
                .is_none(),
            "duplicate submitted public commission"
        );
    }
    ensure!(
        batch.request.model == DEFAULT_CODEX_LUNA_MODEL,
        "unexpected Luna model"
    );
    Ok(answers_by_commission)
}

fn cache_dir() -> Result<PathBuf> {
    let cache = std::env::var_os("PORTIA_LUNA_REWRITE_CACHE")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME").map(|dir| PathBuf::from(dir).join("portia/luna"))
        })
        .or_else(|| {
            std::env::var_os("HOME").map(|dir| PathBuf::from(dir).join(".cache/portia/luna"))
        })
        .context("set PORTIA_LUNA_REWRITE_CACHE to a writable directory")?
        .join(PROTOCOL);
    std::fs::create_dir_all(cache.join("batches"))?;
    std::fs::create_dir_all(cache.join("accepted"))?;
    std::fs::create_dir_all(cache.join("rejected"))?;
    Ok(cache)
}

type Coordinates = BTreeMap<String, Vec<(usize, usize)>>;
type AcceptedBatch = (BatchTranscript, BTreeMap<String, String>);

fn verify_answer(
    trees: &[ScenarioBranchTree],
    coordinates: &Coordinates,
    id: &str,
    utterance: &str,
) -> Result<()> {
    for &(t, n) in &coordinates[id] {
        let tree = &trees[t];
        let node = &tree.nodes[n];
        validate_pair(tree, node, &node.user_prompt, utterance)
            .with_context(|| format!("tree {} node {n}", tree.tree_id))?;
    }
    Ok(())
}

fn submit_batch(
    transport: &SharedRewriteTransport,
    mut inputs: BTreeMap<String, Commission>,
    trees: &[ScenarioBranchTree],
    coordinates: &Coordinates,
    cache: &Path,
) -> Result<Vec<AcceptedBatch>> {
    let mut accepted = Vec::new();
    let mut feedback = String::new();
    let mut chat = transport.spawn_instance();
    for attempt in 0..5 {
        let request = batch_request(&inputs, &feedback)?;
        let raw_response = chat.complete_chat_with_schema(&request, Some(&schema()))?;
        let batch = BatchTranscript {
            request,
            raw_response,
        };
        let hash = digest(&batch)?;
        crate::write_json_atomic_persist(
            &cache.join("batches").join(format!("{hash}.json")),
            &batch,
        )?;
        let answers = match batch_answers(&batch) {
            Ok(answers) => answers,
            Err(err) => {
                crate::write_json_atomic_persist(
                    &cache.join("rejected").join(format!("{hash}.json")),
                    &err.to_string(),
                )?;
                feedback =
                    "Match the required JSON schema and return every submitted id exactly once."
                        .into();
                continue;
            }
        };
        feedback.clear();
        let mut ok = BTreeMap::new();
        let mut rejected = BTreeMap::new();
        for (id, natural) in answers {
            match verify_answer(trees, coordinates, &id, &natural) {
                Ok(()) => {
                    crate::write_json_atomic_persist(
                        &cache.join("accepted").join(format!("{id}.json")),
                        &hash,
                    )?;
                    inputs.remove(&id);
                    ok.insert(id, natural);
                }
                Err(err) => {
                    use std::fmt::Write;
                    rejected.insert(id.clone(), format!("{err:#}"));
                    let job = &inputs[&id];
                    if let Some((n, edits)) = job
                        .allowed_edits
                        .iter()
                        .filter(|(_, edits)| !edits.is_empty())
                        .max_by_key(|(_, edits)| edits.len())
                    {
                        let exemplars = edits
                            .iter()
                            .cycle()
                            .skip(attempt)
                            .take(edits.len().min(3))
                            .collect::<Vec<_>>();
                        writeln!(feedback, "{id}: Start from body index {n}. Eligible phrase changes include {}. Change a phrase in that body without adjusting unrelated words. Retain the rest verbatim, including punctuation. Replacing only courtesy text is insufficient.", serde_json::to_string(&exemplars)?)?;
                    }
                }
            }
        }
        if !rejected.is_empty() {
            crate::write_json_atomic_persist(
                &cache.join("rejected").join(format!("{hash}.json")),
                &rejected,
            )?;
        }
        if !ok.is_empty() {
            accepted.push((batch, ok));
        }
        if inputs.is_empty() {
            return Ok(accepted);
        }
    }
    anyhow::bail!(
        "Luna seal rejected after five attempts; raw batches retained at {}: {feedback}",
        cache.display()
    )
}

struct CachedAnswers {
    seal: LunaSeal,
    outputs: BTreeMap<String, String>,
    pending: Vec<(String, Commission)>,
    current: bool,
}

fn read_cached_answers(
    jobs: &BTreeMap<String, Commission>,
    trees: &[ScenarioBranchTree],
    coordinates: &Coordinates,
    cache: &Path,
    fill: bool,
) -> Result<CachedAnswers> {
    let mut seal = LunaSeal {
        protocol: PROTOCOL.into(),
        batches: BTreeMap::new(),
        accepted: BTreeMap::new(),
    };
    let mut outputs = BTreeMap::new();
    // Revalidate genuine past attempts against the current verifier. A verifier bug
    // fix can admit a previously rejected response without commissioning Luna again.
    // An altered byte invalidates the entire transcript, even when a cache index exists.
    let mut transcripts = Vec::new();
    for entry in std::fs::read_dir(cache.join("batches"))? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "json") {
            transcripts.push(path);
        }
    }
    transcripts.sort_by_key(|path| {
        (
            path.metadata().and_then(|m| m.modified()).ok(),
            path.clone(),
        )
    });
    let mut accepted_indexes = BTreeMap::new();
    for id in jobs.keys() {
        let path = cache.join("accepted").join(format!("{id}.json"));
        if path.try_exists()? {
            accepted_indexes.insert(
                id.clone(),
                serde_json::from_slice::<String>(&std::fs::read(path)?)?,
            );
        }
    }
    let mut candidates = BTreeMap::<String, Vec<(String, String)>>::new();
    let mut raw_batches = BTreeMap::new();
    for path in transcripts {
        let batch: BatchTranscript = serde_json::from_slice(&std::fs::read(&path)?)?;
        let hash = digest(&batch)?;
        ensure!(
            path.file_stem().and_then(|s| s.to_str()) == Some(&hash),
            "cached Luna batch digest mismatch"
        );
        let Ok(answers) = batch_answers(&batch) else {
            continue;
        };
        let mut relevant = false;
        for (id, natural) in answers {
            if jobs.contains_key(&id) {
                candidates
                    .entry(id)
                    .or_default()
                    .push((hash.clone(), natural));
                relevant = true;
            }
        }
        if relevant {
            raw_batches.insert(hash, batch);
        }
    }
    let mut pending = Vec::new();
    for (id, job) in jobs {
        let mut previous = candidates.remove(id).unwrap_or_default();
        previous.sort_by_key(|(hash, _)| accepted_indexes.get(id) != Some(hash));
        if let Some((hash, natural)) = previous
            .into_iter()
            .find(|(_, s)| verify_answer(trees, coordinates, id, s).is_ok())
        {
            if accepted_indexes.get(id) != Some(&hash) && fill {
                crate::write_json_atomic_persist(
                    &cache.join("accepted").join(format!("{id}.json")),
                    &hash,
                )?;
            }
            seal.batches
                .entry(hash.clone())
                .or_insert_with(|| raw_batches[&hash].clone());
            seal.accepted.insert(id.clone(), hash);
            outputs.insert(id.clone(), natural);
        } else {
            pending.push((id.clone(), job.clone()));
        }
    }
    let current = pending.is_empty() && seal.accepted == accepted_indexes;
    Ok(CachedAnswers {
        seal,
        outputs,
        pending,
        current,
    })
}

pub(super) fn seal_luna_bank(
    partition: WorldPartition,
    channel: InteractionChannel,
    seed: u64,
    mut trees: Vec<ScenarioBranchTree>,
    rw: &SharedRewriteTransport,
    concurrency: usize,
) -> Result<NurseryScenarioBankJson> {
    author_personas(&mut trees)?;
    check_public_prefixes(&trees)?;
    let cache = cache_dir()?;
    let mut jobs = BTreeMap::new();
    let mut coordinates = Coordinates::new();
    let mut canonical = BTreeMap::new();
    for (t, tree) in trees.iter().enumerate() {
        let mut requests = BTreeMap::new();
        for (n, node) in tree.nodes.iter().enumerate() {
            let commission = Commission::from_node(tree, node)?;
            let id = commission.id()?;
            coordinates.entry(id.clone()).or_default().push((t, n));
            jobs.insert(id, commission);
            requests.insert(node.node_id(), node.user_prompt.clone());
        }
        canonical.insert(tree.tree_id.clone(), requests);
    }
    // Complete indexes point to immutable, content-addressed transcripts. A cached
    // publication can verify them while another bank is authoring new commissions.
    // A missing or stale decision always re-enters the exclusive fill path and
    // rechecks after acquiring the lock, including any work just committed.
    let complete_index = jobs
        .keys()
        .all(|id| cache.join("accepted").join(format!("{id}.json")).is_file());
    let lock = std::fs::File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(cache.join("seal.lock"))?;
    let mut fill = !complete_index;
    let CachedAnswers {
        mut seal,
        mut outputs,
        pending,
        ..
    } = loop {
        if fill {
            lock.lock()?;
        }
        let found = read_cached_answers(&jobs, &trees, &coordinates, &cache, fill)?;
        if fill || found.current {
            break found;
        }
        fill = true;
    };
    let batches: Vec<BTreeMap<_, _>> = pending
        .chunks(12)
        .map(|s| s.iter().cloned().collect())
        .collect();
    eprintln!(
        "Luna seal: {} cached, {} pending commissions in {} batches",
        outputs.len(),
        pending.len(),
        batches.len()
    );
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::thread::scope(|scope| -> Result<Vec<_>> {
        // Replies from independent batches become durable immediately. A rejection in one
        // commission does not prevent authoring the remainder of the corpus.
        let handles: Vec<_> = (0..concurrency.clamp(1, 8).min(batches.len()))
            .map(|_| {
                scope.spawn(|| {
                    let mut results = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(inputs) = batches.get(i) else {
                            break;
                        };
                        let result = submit_batch(rw, inputs.clone(), &trees, &coordinates, &cache);
                        eprintln!(
                            "Luna batch {}/{}: {}",
                            i + 1,
                            batches.len(),
                            if result.is_ok() {
                                "accepted"
                            } else {
                                "rejected; evidence retained"
                            }
                        );
                        results.push(result);
                    }
                    results
                })
            })
            .collect();
        let mut all = Vec::new();
        let mut failures = Vec::new();
        for handle in handles {
            for result in handle
                .join()
                .map_err(|_| anyhow!("Luna batch worker panicked"))?
            {
                match result {
                    Ok(batch) => all.extend(batch),
                    Err(error) => failures.push(format!("{error:#}")),
                }
            }
        }
        ensure!(
            failures.is_empty(),
            "{} Luna batches failed; evidence retained at {}: {}",
            failures.len(),
            cache.display(),
            failures.join("\n")
        );
        Ok(all)
    })?;
    for (batch, answers) in results {
        let hash = digest(&batch)?;
        for (id, natural) in answers {
            seal.accepted.insert(id.clone(), hash.clone());
            outputs.insert(id, natural);
        }
        seal.batches.insert(hash, batch);
    }
    for (id, where_used) in coordinates {
        for (t, n) in where_used {
            trees[t].nodes[n].user_prompt.clone_from(&outputs[&id]);
        }
    }
    Ok(NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition,
        channel,
        seed,
        rewriter_model: Some(DEFAULT_CODEX_LUNA_MODEL.into()),
        luna_seal: Some(seal),
        selected_prompt_surface: None,
        surface: None,
        trees,
        canonical_intents_by_tree: canonical,
    })
}

impl LunaSeal {
    fn verified_receipts(&self, bank: &NurseryScenarioBankJson) -> Result<BTreeSet<String>> {
        ensure!(
            self.protocol == PROTOCOL
                && bank.rewriter_model.as_deref() == Some(DEFAULT_CODEX_LUNA_MODEL)
                && !bank.channel.is_subagent(),
            "invalid bank Luna seal"
        );
        check_public_prefixes(&bank.trees)?;
        let mut answers = BTreeMap::new();
        let mut submitted_ids = BTreeMap::<String, BTreeSet<String>>::new();
        for (hash, batch) in &self.batches {
            ensure!(digest(batch)? == *hash, "Luna transcript digest mismatch");
            answers.insert(hash, batch_answers(batch)?);
            let submitted: BTreeMap<String, Commission> = serde_json::from_str(
                &batch
                    .request
                    .messages
                    .last()
                    .context("missing Luna request")?
                    .content,
            )?;
            for (original, commission) in submitted {
                submitted_ids
                    .entry(commission.id()?)
                    .or_default()
                    .insert(original);
            }
        }
        let mut used = BTreeSet::new();
        for tree in &bank.trees {
            let canonical = bank
                .canonical_intents_by_tree
                .get(&tree.tree_id)
                .context("missing localized canonical surface")?;
            for node in &tree.nodes {
                let source = canonical
                    .get(&node.node_id())
                    .context("missing node canonical surface")?;
                let id = Commission::from_node(tree, node)?.id()?;
                let (receipt, hash) = self
                    .accepted
                    .get_key_value(&id)
                    .or_else(|| {
                        submitted_ids.get(&id).and_then(|keys| {
                            keys.iter().find_map(|k| self.accepted.get_key_value(k))
                        })
                    })
                    .context("missing accepted Luna receipt")?;
                let expected = answers
                    .get(hash)
                    .and_then(|a| a.get(&id))
                    .context("missing Luna response")?;
                ensure!(
                    expected == &node.user_prompt,
                    "issued Luna prompt differs from raw response"
                );
                validate_pair(tree, node, source, expected)?;
                used.insert(receipt.clone());
            }
        }
        Ok(used)
    }

    pub(super) fn for_bank(&self, bank: &NurseryScenarioBankJson) -> Result<Self> {
        let used = self.verified_receipts(bank)?;
        let accepted: BTreeMap<_, _> = used.into_iter().map(|id| {
            let batch = self.accepted[&id].clone();
            (id, batch)
        }).collect();
        let referenced: BTreeSet<_> = accepted.values().collect();
        let batches = referenced.into_iter().map(|hash| (hash.clone(), self.batches[hash].clone())).collect();
        Ok(Self { protocol: self.protocol.clone(), accepted, batches })
    }

    pub(super) fn verify(&self, bank: &NurseryScenarioBankJson) -> Result<()> {
        let used = self.verified_receipts(bank)?;
        ensure!(
            used.iter().eq(self.accepted.keys())
                && self.batches.keys().collect::<BTreeSet<_>>() == self.accepted.values().collect(),
            "unreferenced Luna receipt"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth_user::ChatCompletionTransport;
    use portia_nursery::procedural_sql::tree::build_development_eval_portfolio_for_channel;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    #[derive(Clone)]
    struct TestTransport(Arc<AtomicUsize>);

    impl ChatCompletionTransport for TestTransport {
        fn complete_chat(&mut self, request: &ChatCompletionRequest) -> Result<String> {
            let jobs: BTreeMap<String, Commission> =
                serde_json::from_str(&request.messages.last().unwrap().content)?;
            let invalid = self.0.fetch_add(1, Ordering::SeqCst) == 0;
            let answers: Vec<_> = jobs
                .into_iter()
                .map(|(id, c)| {
                    let utterance = if invalid {
                        format!("{} Assume the answer is yes.", c.canonical)
                    } else {
                        let mut authored = None;
                        for (index, edits) in &c.allowed_edits {
                            let body = &c.equivalent_bodies[*index];
                            for (from, replacements) in edits {
                                if let Some(start) = body.find(from).or_else(|| body.to_ascii_lowercase().find(from)) {
                                    for replacement in replacements {
                                        let mut new = body.clone();
                                        new.replace_range(start..start + from.len(), replacement);
                                        if c.equivalent_bodies
                                            .iter()
                                            .all(|v| distinct_body(v, &new, c.language, c.address_form))
                                            && same_commission(body, &new, c.language, c.address_form)
                                        {
                                            authored = Some(new);
                                            break;
                                        }
                                    }
                                }
                                if authored.is_some() {
                                    break;
                                }
                            }
                            if authored.is_some() {
                                break;
                            }
                        }
                        authored.expect("fixture offers a substantive body edit")
                    };
                    Answer { id, utterance }
                })
                .collect();
            Ok(serde_json::to_string(
                &serde_json::json!({"answers":answers}),
            )?)
        }
    }

    #[test]
    fn rejected_raw_response_is_retained_and_only_accepted_bytes_are_selectable() -> Result<()> {
        let channel = InteractionChannel::HumanColleague;
        let mut trees = build_development_eval_portfolio_for_channel(
            channel,
            321,
            portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
        );
        trees.truncate(1);
        author_personas(&mut trees)?;
        let tree = &trees[0];
        let mut jobs = BTreeMap::new();
        let mut coords = Coordinates::new();
        let mut canonical = BTreeMap::new();
        for (n, node) in tree.nodes.iter().enumerate() {
            let c = Commission::from_node(tree, node)?;
            let id = c.id()?;
            jobs.insert(id.clone(), c);
            coords.entry(id).or_default().push((0, n));
            canonical.insert(n, node.user_prompt.clone());
        }
        let cache = tempfile::tempdir()?;
        for sub in ["accepted", "batches", "rejected"] {
            std::fs::create_dir(cache.path().join(sub))?;
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let rw = SharedRewriteTransport::new(TestTransport(calls.clone()), "test fixture");
        let result = submit_batch(&rw, jobs.clone(), &trees, &coords, cache.path())?;
        let indexed = read_cached_answers(&jobs, &trees, &coords, cache.path(), false)?;
        assert!(indexed.current);
        assert_eq!(indexed.outputs.len(), jobs.len());
        let (id, accepted) = indexed.seal.accepted.first_key_value().unwrap();
        let path = cache.path().join("accepted").join(format!("{id}.json"));
        crate::write_json_atomic_persist(&path, &"stale index")?;
        let stale = read_cached_answers(&jobs, &trees, &coords, cache.path(), false)?;
        assert!(!stale.current);
        assert!(stale.pending.is_empty());
        assert_eq!(
            serde_json::from_slice::<String>(&std::fs::read(&path)?)?,
            "stale index"
        );
        read_cached_answers(&jobs, &trees, &coords, cache.path(), true)?;
        assert_eq!(
            &serde_json::from_slice::<String>(&std::fs::read(path)?)?,
            accepted
        );
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(std::fs::read_dir(cache.path().join("batches"))?.count(), 2);
        let mut seal = LunaSeal {
            protocol: PROTOCOL.into(),
            batches: BTreeMap::new(),
            accepted: BTreeMap::new(),
        };
        let tree_id = trees[0].tree_id.clone();
        for (batch, answers) in result {
            let hash = digest(&batch)?;
            for (id, natural) in answers {
                for &(t, n) in &coords[&id] {
                    trees[t].nodes[n].user_prompt.clone_from(&natural);
                }
                seal.accepted.insert(id, hash.clone());
            }
            seal.batches.insert(hash, batch);
        }
        let mut bank = NurseryScenarioBankJson {
            partition: WorldPartition::HeldOutEval,
            channel,
            seed: 321,
            schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
            surface: None,
            trees,
            rewriter_model: Some(DEFAULT_CODEX_LUNA_MODEL.into()),
            selected_prompt_surface: None,
            luna_seal: Some(seal),
            canonical_intents_by_tree: BTreeMap::from([(tree_id.clone(), canonical.clone())]),
        };
        let published = bank.content_identity()?;
        for choice in [StoredPromptSurface::Canonical, StoredPromptSurface::Luna] {
            bank.select_prompt_surface(Some(choice))?;
            let (tree, _) = bank.prepare_tree(bank.trees[0].clone(), None, BankSchemaRequest::Recorded, None, 1, None)?;
            assert_eq!(
                tree.nodes[0].user_prompt == canonical[&0],
                choice == StoredPromptSurface::Canonical
            );
            assert_eq!(published, bank.content_identity()?);
            crate::verify_scenario_bank_sqlite_h0(&bank)?;

            let mut arm = tree;
            arm.nodes.truncate(1);
            arm.source_episode_index = Some(arm.source_episode_index());
            let source_index = arm.episode_index;
            arm.episode_index = 1;
            arm.tree_id.push_str("__arm");
            let subset = super::super::boundary_twin_bank(&bank, vec![(source_index, arm)])?;
            let saved = serde_json::to_vec(&subset)?;
            let loaded: NurseryScenarioBankJson = serde_json::from_slice(&saved)?;
            let seal = loaded.luna_seal.as_ref().unwrap();
            assert_eq!(seal.accepted.len(), 1);
            assert_eq!(seal.batches.len(), 1);
            assert_eq!(loaded.trees[0].nodes[0].user_prompt, bank.trees[0].nodes[0].user_prompt);
            assert_eq!(loaded.content_identity()?.bank_inventory[&loaded.trees[0].tree_id].source_episode_index,
                Some(source_index));
        }
        bank.trees[0].nodes[0].user_prompt.push_str(" fabricated");
        assert!(bank.content_identity().is_err());
        Ok(())
    }
}

#[test]
fn calibration_commissions_publish_and_reload_with_their_reference_language() -> Result<()> {
    use crate::nursery_cmd::oracle_capture::DEFAULT_ORACLE_CAPTURE_SEED;
    use portia_nursery::procedural_sql::{calibration_corpus_for_channel, DbProjectionOp, InteractionChannel, ScenarioLanguage, WorldPartition};
    let channel = InteractionChannel::HumanColleague;
    // The erased-contract child in the third sampled physical family was the first
    // default-seed publication failure. Exercise the real generator and native saver.
    let tree = calibration_corpus_for_channel(
        channel,
        None,
        5,
        DEFAULT_ORACLE_CAPTURE_SEED,
        None,
        portia_nursery::procedural_sql::EntityNameStyle::RealisticCorporate,
    )
        .into_iter().find(|t| matches!(t.world.causal_state().projection, DbProjectionOp::Billing { retained_history: false }))
        .context("missing the erased-contract calibration arm")?;
    let language = tree.nodes[0].language();
    ensure!(language != ScenarioLanguage::English && tree.nodes.iter().all(|n| n.language() == language));
    let trees = vec![tree];
    let bank = super::rewrite_trees_into_bank(WorldPartition::CalibrationTrain, channel, DEFAULT_ORACLE_CAPTURE_SEED, trees, None, 1)?;
    let scratch = tempfile::tempdir()?;
    let path = scratch.path().join("calibration.json");
    super::save_verified_scenario_bank_json(&bank, &path)?;
    let loaded = super::load_scenario_bank_json(&path)?;
    ensure!(loaded.content_identity()? == bank.content_identity()?, "authored commission changed during publication");
    Ok(())
}
