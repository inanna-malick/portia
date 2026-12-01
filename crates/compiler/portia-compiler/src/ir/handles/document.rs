//! A document owns all local references in its circuit, capture stages and physical slots.
//! Encoding numbers are assigned at the first defining occurrence in the ordered circuit.
//! Importing another document allocates a fresh instance. Sharing requires a typed binding.

use super::{circuit_serde::RawCircuit, Axis, KeySpanLocus, Locus, TriggerHandle};
use crate::ir::{CaptureStageSpec, Circuit, Organ, PointerActuation};
use portia_arch::ir_id::{IrNamespace, IrScope, IrTag, ScopedIrId};
use std::{collections::BTreeMap, num::NonZeroU64};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Symbol {
    kind: &'static str,
    namespace: IrNamespace,
    number: NonZeroU64,
}

impl Symbol {
    fn of<T: IrTag>(id: ScopedIrId<T>) -> Self {
        Self {
            kind: T::PREFIX,
            namespace: id.namespace(),
            number: id.symbol(),
        }
    }
    fn typed<T: IrTag>(self) -> ScopedIrId<T> {
        debug_assert_eq!(self.kind, T::PREFIX);
        match self.namespace {
            IrNamespace::RecipeDeterministic(scope) => ScopedIrId::recipe(scope, self.number),
            IrNamespace::LocalScoped(scope) => ScopedIrId::local(scope, self.number),
        }
    }
}

/// Placement names become document-owned together with their associated triggers.
pub trait PlacementSymbols {
    fn remap_sensor(
        &mut self,
        f: impl FnOnce(portia_arch::ir_id::LocusId) -> portia_arch::ir_id::LocusId,
    );
}
impl PlacementSymbols for portia_core::LoopSiteCoord {
    fn remap_sensor(
        &mut self,
        _: impl FnOnce(portia_arch::ir_id::LocusId) -> portia_arch::ir_id::LocusId,
    ) {
    }
}
impl PlacementSymbols for crate::ir::StagePlacement {
    fn remap_sensor(
        &mut self,
        f: impl FnOnce(portia_arch::ir_id::LocusId) -> portia_arch::ir_id::LocusId,
    ) {
        if let Self::ProfileGuided { constraint, .. } = self {
            constraint.sensor_anchor = constraint.sensor_anchor.map(f);
        }
    }
}

/// Substitutions supplied when independently authored circuit fragments intentionally share state.
#[derive(Debug, Default, Clone)]
pub struct IrBindings(BTreeMap<Symbol, Symbol>);

impl IrBindings {
    pub fn bind<T: IrTag>(
        &mut self,
        declaration: ScopedIrId<T>,
        target: ScopedIrId<T>,
    ) -> Result<(), String> {
        let source = Symbol::of(declaration);
        let target = Symbol::of(target);
        if self.0.get(&source).is_some_and(|old| *old != target) {
            return Err(format!("conflicting {} import binding", T::PREFIX));
        }
        self.0.insert(source, target);
        Ok(())
    }
    pub fn instantiate<P: Clone + PlacementSymbols>(
        &self,
        fragment: &Circuit<P>,
    ) -> Result<Circuit<P>, String> {
        let mut out = fragment.clone();
        let mut document = IrDocument::new();
        let mut bindings = self.0.clone();
        visit_circuit(
            &mut out,
            &mut Instantiate {
                document: &mut document,
                bindings: &mut bindings,
            },
        );
        if let Some(unused) = bindings.keys().next() {
            return Err(format!(
                "{} import binding does not name a fragment declaration",
                unused.kind
            ));
        }
        Ok(out)
    }
}

#[derive(Debug)]
pub struct IrDocument {
    owner: IrScope,
    published: BTreeMap<Symbol, Symbol>,
    imported: BTreeMap<Symbol, Symbol>,
    next: BTreeMap<&'static str, u64>,
}

impl Default for IrDocument {
    fn default() -> Self {
        Self::new()
    }
}

impl IrDocument {
    pub fn new() -> Self {
        Self {
            owner: IrScope::fresh(),
            published: BTreeMap::new(),
            imported: BTreeMap::new(),
            next: BTreeMap::new(),
        }
    }

    fn allocate<T: IrTag>(&mut self, scope: IrScope) -> ScopedIrId<T> {
        let next = self.next.entry(T::PREFIX).or_insert(0);
        *next = next.checked_add(1).expect("IR document too large");
        ScopedIrId::local(
            scope,
            NonZeroU64::new(*next).expect("document numbering starts at one"),
        )
    }

    fn encode<T: IrTag>(&mut self, id: ScopedIrId<T>) -> ScopedIrId<T> {
        let source = Symbol::of(id);
        if let Some(previous) = self.published.get(&source) {
            return previous.typed();
        }
        let wire = self.allocate(IrScope::DOCUMENT);
        self.published.insert(source, Symbol::of(wire));
        self.imported.insert(Symbol::of(wire), source);
        wire
    }

    fn decode<T: IrTag>(&mut self, id: ScopedIrId<T>) -> ScopedIrId<T> {
        let wire = Symbol::of(id);
        if let Some(previous) = self.imported.get(&wire) {
            return previous.typed();
        }
        let local = self.allocate(self.owner);
        self.imported.insert(wire, Symbol::of(local));
        local
    }

    /// Resolve a published number against exactly the plan that emitted it.
    pub fn published_id<T: IrTag>(&self, local: ScopedIrId<T>) -> Option<ScopedIrId<T>> {
        self.published
            .get(&Symbol::of(local))
            .copied()
            .map(Symbol::typed)
    }
    pub fn local_id<T: IrTag>(&self, published: ScopedIrId<T>) -> Option<ScopedIrId<T>> {
        self.imported
            .get(&Symbol::of(published))
            .copied()
            .map(Symbol::typed)
    }

    pub fn serialize_circuit_json(&mut self, circuit: &Circuit) -> serde_json::Result<String> {
        let mut copy = circuit.clone();
        self.encode_circuit(&mut copy);
        serde_json::to_string(&RawCircuit::from(&copy))
    }
    pub fn deserialize_circuit_json(&mut self, source: &str) -> serde_json::Result<Circuit> {
        let mut circuit = serde_json::from_str::<RawCircuit<_>>(source)?.into();
        self.decode_circuit(&mut circuit);
        Ok(circuit)
    }

    pub(crate) fn from_allocation(plan: &crate::ir::regalloc::RegisterAllocationPlan) -> Self {
        let mut document = Self::new();
        for allocated in &plan.allocated_wires {
            document.encode_circuit(&mut Circuit::wire(allocated.wire.clone()));
        }
        document
    }
    pub(crate) fn published_clipboard(
        &self,
        mut clipboard: crate::wire::PinIntentSpec,
    ) -> Result<crate::wire::PinIntentSpec, crate::error::V2CompilerError> {
        let mut lookup = Lookup {
            bindings: &self.published,
            missing: None,
        };
        for slot in &mut clipboard.slots {
            slot.id = lookup.id(slot.id);
        }
        clipboard.map_driver_loci(|locus| lookup.id(locus));
        if let Some(reason) = lookup.missing {
            return Err(crate::error::V2CompilerError::WireIntegrity(reason));
        }
        Ok(clipboard)
    }

    pub(super) fn encode_circuit<P: PlacementSymbols>(&mut self, circuit: &mut Circuit<P>) {
        visit_circuit(circuit, &mut Export(self));
    }
    pub(super) fn decode_circuit<P: PlacementSymbols>(&mut self, circuit: &mut Circuit<P>) {
        visit_circuit(circuit, &mut Import(self));
    }

    pub(crate) fn encode_parts(
        &mut self,
        circuit: Option<&mut Circuit>,
        stages: &mut [CaptureStageSpec],
    ) -> Result<(), String> {
        if let Some(c) = circuit {
            self.encode_circuit(c);
            resolve_stages(stages, &self.published)
        } else {
            self.recipe_stages(stages)
        }
    }

    pub(crate) fn decode_parts(
        &mut self,
        circuit: Option<&mut Circuit>,
        stages: &mut [CaptureStageSpec],
    ) -> Result<(), String> {
        if let Some(c) = circuit {
            self.decode_circuit(c);
            resolve_stages(stages, &self.imported)
        } else {
            self.recipe_stages(stages)
        }
    }

    fn recipe_stages(&mut self, stages: &mut [CaptureStageSpec]) -> Result<(), String> {
        // Compact SQL reconstructs its circuit from a separate typed recipe. The adapter
        // checks these stages against that elaboration; locals have no owner in this form.
        let mut recipes = RecipeReferences {
            doc: self,
            invalid: false,
        };
        visit_stages(stages, &mut recipes);
        if recipes.invalid {
            Err("local capture reference without a circuit definition".into())
        } else {
            Ok(())
        }
    }
}

trait Remap {
    fn id<T: IrTag>(&mut self, id: ScopedIrId<T>) -> ScopedIrId<T>;
    fn trigger(&mut self, handle: TriggerHandle) -> TriggerHandle {
        match handle {
            TriggerHandle::Locus(l) => Locus::from_id(self.id(l.id())).into(),
            TriggerHandle::Axis(a) => Axis::from_id(self.id(a.id())).into(),
        }
    }
}
struct Export<'a>(&'a mut IrDocument);
impl Remap for Export<'_> {
    fn id<T: IrTag>(&mut self, id: ScopedIrId<T>) -> ScopedIrId<T> {
        self.0.encode(id)
    }
}
struct Instantiate<'a> {
    document: &'a mut IrDocument,
    bindings: &'a mut BTreeMap<Symbol, Symbol>,
}
impl Remap for Instantiate<'_> {
    fn id<T: IrTag>(&mut self, id: ScopedIrId<T>) -> ScopedIrId<T> {
        let declaration = Symbol::of(id);
        if let Some(target) = self.bindings.remove(&declaration) {
            self.document.imported.insert(declaration, target);
        }
        self.document.decode(id)
    }
}

struct Import<'a>(&'a mut IrDocument);
impl Remap for Import<'_> {
    fn id<T: IrTag>(&mut self, id: ScopedIrId<T>) -> ScopedIrId<T> {
        self.0.decode(id)
    }
}

struct Lookup<'a> {
    bindings: &'a BTreeMap<Symbol, Symbol>,
    missing: Option<String>,
}
impl Remap for Lookup<'_> {
    fn id<T: IrTag>(&mut self, id: ScopedIrId<T>) -> ScopedIrId<T> {
        if let Some(target) = self.bindings.get(&Symbol::of(id)) {
            return target.typed();
        }
        self.missing
            .get_or_insert_with(|| format!("reference to undeclared {id}"));
        id
    }
}
fn resolve_stages(
    stages: &mut [CaptureStageSpec],
    bindings: &BTreeMap<Symbol, Symbol>,
) -> Result<(), String> {
    let mut lookup = Lookup {
        bindings,
        missing: None,
    };
    visit_stages(stages, &mut lookup);
    match lookup.missing {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
struct RecipeReferences<'a> {
    doc: &'a mut IrDocument,
    invalid: bool,
}
impl Remap for RecipeReferences<'_> {
    fn id<T: IrTag>(&mut self, id: ScopedIrId<T>) -> ScopedIrId<T> {
        if matches!(id.namespace(), IrNamespace::RecipeDeterministic(_)) {
            let k = Symbol::of(id);
            self.doc.published.insert(k, k);
            self.doc.imported.insert(k, k);
        } else {
            self.invalid = true;
        }
        id
    }
}

fn visit_circuit<P: PlacementSymbols>(c: &mut Circuit<P>, map: &mut impl Remap) {
    match c {
        Circuit::Wire(w) => {
            w.trigger = map.trigger(w.trigger);
            w.placement.remap_sensor(|l| map.id(l));
            match &mut w.organ {
                Organ::EpistemicRead { bus, .. } | Organ::EpistemicStamp { bus, .. } => {
                    bus.id = map.id(bus.id())
                }
                Organ::DampHeadwind { passed_twin, .. } => {
                    *passed_twin = Locus::from_id(map.id(passed_twin.id()))
                }
                Organ::ReflexGateClamp {
                    benign_contrast: Some(l),
                    ..
                } => *l = Locus::from_id(map.id(l.id())),
                Organ::SubmergedPointer {
                    actuation: PointerActuation::AttendNaturalKeys { key_span, .. },
                    ..
                } => *key_span = KeySpanLocus::from_id(map.id(key_span.id())),
                Organ::PinIntent { clipboard } => {
                    clipboard.map_driver_loci(|locus| map.id(locus));
                    for slot in &mut clipboard.slots {
                        slot.id = map.id(slot.id);
                    }
                }
                Organ::ReflexGateClamp {
                    benign_contrast: None,
                    ..
                }
                | Organ::SubmergedPointer { .. }
                | Organ::MarginAssist { .. }
                | Organ::DeltaNetControl { .. }
                | Organ::ResidualRotation { .. } => {}
            }
        }
        Circuit::Parallel(a, b) | Circuit::Seq(a, b) | Circuit::Inhibit { high: a, low: b } => {
            visit_circuit(a, map);
            visit_circuit(b, map);
        }
        Circuit::Mounted { inner, .. } | Circuit::Scoped { inner, .. } => visit_circuit(inner, map),
    }
}

fn visit_stages(stages: &mut [CaptureStageSpec], map: &mut impl Remap) {
    for stage in stages {
        stage.triggers = stage
            .triggers
            .iter()
            .map(|&(h, layer)| (map.trigger(h), layer))
            .collect();
        stage.key_spans = stage
            .key_spans
            .iter()
            .map(|&(h, window)| (KeySpanLocus::from_id(map.id(h.id())), window))
            .collect();
        stage.benign_contrasts = stage
            .benign_contrasts
            .iter()
            .map(|&(h, layer)| (Locus::from_id(map.id(h.id())), layer))
            .collect();
    }
}
