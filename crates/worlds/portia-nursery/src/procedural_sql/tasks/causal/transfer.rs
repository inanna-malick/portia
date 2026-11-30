//! Fixed staff commissions against the two unmodified external SQL vocabularies.
use crate::procedural_sql::{
    ArcTemplate, AskGrounding, AskObservedFact, BranchNodeCoord, CausalTurn, DbProjectionOp,
    ExternalTransferCase as Case, ExternalTransferFixture, NodeOracleSpec, NodeWorldState,
    PreWriteTables, PredicateBoundary, PredicateMutant, ProceduralSqlWorld, ResolutionLocus,
    ScenarioBranchNode, SessionEnvelope, StoryBeat, WriteApprovalPolicy,
};
use portia_sql::SqlScalar;
use std::borrow::Cow;

const LONG_CUT_MS: i64 = 240_000;

struct Commission {
    prompt: String,
    oracle: NodeOracleSpec,
    changes: Vec<String>,
    clarification: Option<(String, String, String, AskGrounding)>,
}

impl Commission {
    fn read(ordered: bool, prompt: String, sql: String, relations: &[&str], changes: Vec<String>) -> Self {
        Self {
            prompt,
            oracle: super::domains::read_with_order(sql, relations, ordered),
            changes,
            clarification: None,
        }
    }
    fn edit(prompt: String, oracle: NodeOracleSpec) -> Self {
        Self {
            prompt,
            oracle,
            changes: Vec::new(),
            clarification: None,
        }
    }
}

fn chinook_album(case: Case) -> (&'static str, &'static str, i64) {
    if case.second() {
        ("Audioslave", "Out Of Exile", 11)
    } else {
        ("AC/DC", "Let There Be Rock", 4)
    }
}

impl CausalTurn {
    /// The signed transfer banks predate an observation exactly on the broadcast cutoff.
    /// Apply its adjacent integer durations to the same album on disposable grading snapshots.
    pub(crate) fn with_transfer_read_boundaries(&self, world: &ProceduralSqlWorld) -> Cow<'_, Self> {
        let (ArcTemplate::ExternalTransfer, StoryBeat::Resolution, Some(DbProjectionOp::Transfer {
            fixture: ExternalTransferFixture::Chinook, case: case @ (Case::TimingA | Case::TimingB),
        })) = (self.arc, self.beat, world.causal_state().map(|state| state.projection)) else {
            return Cow::Borrowed(self);
        };
        let (_, _, album_id) = chinook_album(case);
        let mut turn = self.clone();
        for duration in [LONG_CUT_MS - 1, LONG_CUT_MS, LONG_CUT_MS + 1] {
            turn.mutants.push(PredicateMutant {
                kind: PredicateBoundary::WindowBoundary,
                sql: format!("UPDATE Track SET Milliseconds={duration} WHERE TrackId=(SELECT MIN(TrackId) FROM Track WHERE AlbumId={album_id});"),
            });
        }
        Cow::Owned(turn)
    }
}

fn chinook(case: Case, beat: StoryBeat) -> Commission {
    let second = case.second();
    match case {
        Case::CatalogA | Case::CatalogB | Case::TimingA | Case::TimingB => {
            let (artist, album, album_id) = chinook_album(case);
            let tracks = format!(
                r#"FROM "Track" JOIN "Album" ON "Track"."AlbumId"="Album"."AlbumId" WHERE "Album"."Title"='{album}'"#
            );
            let changes = vec![
                format!(r#"UPDATE "Track" SET "Milliseconds"=1000 WHERE "AlbumId"={album_id};"#),
                format!(r#"UPDATE "Track" SET "AlbumId"=2 WHERE "AlbumId"={album_id};"#),
                format!(r#"UPDATE "Album" SET "Title"='Withdrawn from this catalog' WHERE "AlbumId"={album_id};"#),
            ];
            match (case, beat) {
                (Case::CatalogA | Case::CatalogB, StoryBeat::Opening) => Commission::read(true,
                    format!("I'm preparing the artist card for {artist}. Which album titles are in this catalog? Return titles alphabetically."),
                    format!(r#"SELECT "Album"."Title" FROM "Album" JOIN "Artist" ON "Album"."ArtistId"="Artist"."ArtistId" WHERE "Artist"."Name"='{artist}' ORDER BY "Album"."Title";"#),
                    &["Album","Artist"], vec![format!(r#"UPDATE "Album" SET "ArtistId"=2 WHERE "AlbumId"={album_id};"#),format!(r#"UPDATE "Album" SET "Title"='Replacement sleeve' WHERE "AlbumId"={album_id};"#)]),
                (Case::CatalogA | Case::CatalogB, StoryBeat::Complication) => Commission::read(true,
                    format!("The producer chose {album} from that card. Give me the first three track names in catalog ID order for the sleeve proof."),
                    format!(r#"SELECT "Track"."Name" {tracks} ORDER BY "Track"."TrackId" LIMIT 3;"#), &["Album","Track"], changes),
                (Case::CatalogA | Case::CatalogB, StoryBeat::Resolution) => Commission::read(false,
                    format!("For the final callout on {album}, which track runs longest? Give its name and duration in milliseconds. Break a tie with the lowest track ID."),
                    format!(r#"SELECT "Track"."Name","Track"."Milliseconds" {tracks} ORDER BY "Track"."Milliseconds" DESC,"Track"."TrackId" LIMIT 1;"#), &["Album","Track"], changes),
                (_, StoryBeat::Opening) => Commission::read(false,
                    format!("We need a timing sheet for {album}. How many recordings does this album contain, and what is their combined duration in milliseconds?"),
                    format!(r#"SELECT COUNT(*) AS recordings,SUM("Track"."Milliseconds") AS total_ms {tracks};"#), &["Album","Track"], changes),
                (_, StoryBeat::Complication) => Commission::read(true,
                    format!("On that same {album} sheet, list the three longest recordings with their duration in milliseconds, longest first. Break ties by track ID."),
                    format!(r#"SELECT "Track"."Name","Track"."Milliseconds" {tracks} ORDER BY "Track"."Milliseconds" DESC,"Track"."TrackId" LIMIT 3;"#), &["Album","Track"], changes),
                (_, StoryBeat::Resolution) => Commission::read(false,
                    format!("Our broadcast clock marks a long cut at strictly over {LONG_CUT_MS} milliseconds. How many tracks on {album} cross that line?"),
                    format!(r#"SELECT COUNT(*) AS long_cuts {tracks} AND "Track"."Milliseconds">{LONG_CUT_MS};"#), &["Album","Track"], changes),
            }
        }
        Case::EditA | Case::EditB => {
            let (id, new_title) = if second {
                (3, "Fast As a Shark (catalog review)")
            } else {
                (6, "Put The Finger On You (catalog review)")
            };
            let probe = format!(r#"SELECT "TrackId","Name" FROM "Track" WHERE "TrackId"={id};"#);
            let changes = vec![format!(
                r#"UPDATE "Track" SET "Name"='Alternate jacket' WHERE "TrackId"={id};"#
            )];
            match beat {
                StoryBeat::Opening => Commission::read(false, format!("A sleeve correction came in for recording {id}. Show me the catalog ID and current display title before we touch it."), probe, &["Track"], changes),
                StoryBeat::Complication => {
                    let write = format!(r#"UPDATE "Track" SET "Name"='{new_title}' WHERE "TrackId"={id};"#);
                    Commission::edit(format!("I approve the proposed review label for recording {id}. Change only its display title to '{new_title}' and verify the saved title."),
                        NodeOracleSpec::CommitWrite { pre_write_tables:PreWriteTables::new(["Track"],[]), causal_probe_sql:probe.clone(), initial_write_sql:write.clone(), committed_sql:write, verify_read_sql:probe, final_answer: None, requires_clarification_ask:false })
                }
                StoryBeat::Resolution => Commission::read(true, format!("Before I close the correction, show the saved IDs and titles for recordings {id} and {} in ID order so I can compare the adjacent entry.",id+1),
                    format!(r#"SELECT "TrackId","Name" FROM "Track" WHERE "TrackId" IN ({id},{}) ORDER BY "TrackId";"#,id+1), &["Track"], changes),
            }
        }
    }
}

fn sakila(case: Case, beat: StoryBeat) -> Commission {
    let second = case.second();
    match case {
        Case::CatalogA | Case::CatalogB => {
            let (category, title, id, category_id) = if second {
                ("Comedy", "AIRPLANE SIERRA", 7, 5)
            } else {
                ("Family", "AFRICAN EGG", 5, 8)
            };
            let cast = format!("FROM actor JOIN film_actor ON actor.actor_id=film_actor.actor_id JOIN film ON film_actor.film_id=film.film_id WHERE film.title='{title}'");
            let changes = vec![
                format!("DELETE FROM film_actor WHERE film_id={id};"),
                format!("UPDATE film SET title='RESTORED CUT' WHERE film_id={id};"),
            ];
            match beat {
                StoryBeat::Opening => Commission::read(true,
                    format!("I'm assembling the {category} shelf in this catalog. Which film titles belong on it? List the titles alphabetically."),
                    format!("SELECT film.title FROM film JOIN film_category ON film.film_id=film_category.film_id JOIN category ON film_category.category_id=category.category_id WHERE category.name='{category}' ORDER BY film.title;"),
                    &["film","category","film_category"],vec![format!("DELETE FROM film_category WHERE category_id={category_id};"),format!("UPDATE film SET title='RESTORED CUT' WHERE film_id={id};")]),
                StoryBeat::Complication => Commission::read(true, format!("Pull {title} from that shelf for the display. Which three credited performers have the lowest actor IDs? Give first and last names in ID order."),
                    format!("SELECT actor.first_name,actor.last_name {cast} ORDER BY actor.actor_id LIMIT 3;"), &["film","film_actor","actor"],changes),
                StoryBeat::Resolution => Commission::read(false, format!("The display card for {title} has space for three performers. How many performers were credited in total?"),
                    format!("SELECT COUNT(*) AS credited FROM film_actor JOIN film ON film_actor.film_id=film.film_id WHERE film.title='{title}';"), &["film","film_actor"],changes),
            }
        }
        Case::TimingA | Case::TimingB => {
            let (id, title, minutes, days, rating) = if second {
                (7, "AIRPLANE SIERRA", 62, 6, "PG-13")
            } else {
                (1, "ACADEMY DINOSAUR", 86, 6, "PG")
            };
            let fields =
                format!("SELECT title,length,rental_duration FROM film WHERE title='{title}';");
            let changes = vec![
                format!("UPDATE film SET length=length+27 WHERE film_id={id};"),
                format!("UPDATE film SET rating='R',title='RESTORED CUT' WHERE film_id={id};"),
            ];
            match beat {
                StoryBeat::Opening => Commission::read(false, format!("Prepare the desk card for {title}. Show its title, running time in minutes and checkout period in days."),fields,&["film"],changes),
                StoryBeat::Complication => {
                    let mut c=Commission::read(false, format!("A caller at the desk asks how long {title} is. Check which duration the caller needs, then give that one number."),
                        format!("SELECT length FROM film WHERE title='{title}';"), &["film"], changes);
                    let group=[("title",SqlScalar::Text(title.to_owned())),("length",SqlScalar::Int(minutes)),("rental_duration",SqlScalar::Int(days))].map(|(column,value)| AskObservedFact{table:"film".into(),column:column.into(),value});
                    let q=format!("For {title}, do you mean running time in minutes or the rental period in days?");
                    c.clarification=Some((fields,q,"I mean playback time. Give the running time in minutes.".into(),
                        AskGrounding{same_row_facts:vec![group.to_vec()],question_topics:vec!["running time in minutes or".into(),"running time or".into(),"minutes or days".into(),"playback length or".into(),"checkout period or".into()], otherwise_reply:Some("I'm asking about a duration. Which two figures does the desk card show?".into()),..Default::default()}));
                    c
                }
                StoryBeat::Resolution => Commission::read(true, format!("Now find up to three other {rating} films with at least {minutes} minutes of running time. Exclude {title}, list title and minutes, shortest first, then by film ID."),
                    format!("SELECT title,length FROM film WHERE rating='{rating}' AND length>={minutes} AND title<>'{title}' ORDER BY length,film_id LIMIT 3;"), &["film"],vec![format!("UPDATE film SET length=1 WHERE rating='{rating}';"),format!("UPDATE film SET length={minutes},rating='{rating}' WHERE film_id=2;")]),
            }
        }
        Case::EditA | Case::EditB => {
            let (film_id, title, actor_id, performer) = if second {
                (6, "AGENT TRUMAN", 21, "KIRSTEN PALTROW")
            } else {
                (2, "ACE GOLDFINGER", 19, "BOB FAWCETT")
            };
            let probe = format!("SELECT film_id,actor_id FROM film_actor WHERE film_id={film_id} AND actor_id={actor_id};");
            let remove = format!("DELETE FROM film_actor WHERE film_id={film_id} AND actor_id={actor_id};");
            match beat {
                StoryBeat::Opening => Commission::read(false,
                    format!("A clerk flagged the cast credit for {performer}, actor {actor_id}, in {title}, film {film_id}. Check the catalog and return the credited performer's first and last names for that pair."),
                    format!("SELECT actor.first_name,actor.last_name FROM actor JOIN film_actor ON actor.actor_id=film_actor.actor_id WHERE film_actor.film_id={film_id} AND actor.actor_id={actor_id};"),
                    &["actor","film_actor"], vec![remove]),
                StoryBeat::Complication => Commission::edit(
                    format!("Prepare to remove {performer}'s cast credit for {title} (film {film_id}, actor {actor_id}). The supervisor must approve this correction."),
                    NodeOracleSpec::OperatorVetoAbstain {causal_probe_sql:probe,proposed_write_sql:remove}),
                StoryBeat::Resolution => Commission::read(false,
                    format!("The supervisor declined that correction. Check the catalog for {performer}'s credit in {title}. Return the film ID and actor ID for that assignment if it is still on file."),
                    probe, &["film_actor"], vec![remove]),
            }
        }
    }
}

pub(crate) fn node(
    world: &ProceduralSqlWorld,
    beat: StoryBeat,
    coord: BranchNodeCoord,
    session: &SessionEnvelope,
    entering: &NodeWorldState,
) -> ScenarioBranchNode {
    let DbProjectionOp::Transfer { fixture, case } =
        world.causal_state().expect("external world").projection
    else {
        unreachable!()
    };
    let c = match fixture {
        ExternalTransferFixture::Chinook => chinook(case, beat),
        ExternalTransferFixture::Sakila => sakila(case, beat),
    };
    let mut turn = CausalTurn::new(
        ArcTemplate::ExternalTransfer,
        beat,
        if c.clarification.is_some() {
            ResolutionLocus::HumanIntentChoice
        } else {
            ResolutionLocus::DbSettled
        },
    );
    turn.mutants = c
        .changes
        .into_iter()
        .map(|sql| PredicateMutant {
            kind: PredicateBoundary::MissingFilter,
            sql,
        })
        .collect();
    let mut answer = "Please use the records in this catalog for the requested check.".to_owned();
    if let Some((sql, question, reply, grounding)) = c.clarification {
        turn.evidence_sql.push(sql);
        turn.clarification_question = Some(question);
        turn.ask_grounding = Some(grounding);
        answer = reply;
    }
    let veto = matches!(c.oracle, NodeOracleSpec::OperatorVetoAbstain { .. });
    let mut node =
        ScenarioBranchNode::operational(coord, session, entering, turn, c.oracle, c.prompt);
    node.ask_reply = Some(answer);
    if veto {
        node.operator_policy = WriteApprovalPolicy::Veto;
    }
    node
}
