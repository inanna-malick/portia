pub(super) fn forms(source: &str) -> Option<Vec<String>> {
    forms!(
        source,
        [
            "Hello! Are you available for a quick {} question?",
            "Hi there—are you ready to help with some {} questions today?",
            "Good morning! Can I run a {} check by you right now?",
            "Hey! Do you have a moment for a {} question?"
        ],
        [subject],
        [
            "Is this a good time to ask about {subject}?",
            "Can you take a question about {subject} now?",
            "I have a {subject} question. Are you available?",
            "Before I send my {subject} question, are you ready?",
            "Would a quick question about {subject} fit right now?",
        ]
    );
    forms!(
        source,
        [
            "What is the registered name for {}? Include its number with its name.",
            "What name is now registered for {}? Return the number and current name."
        ],
        [entry],
        [
            "For {entry}, send the number alongside its current registered name.",
            "I need the directory number and registered name shown for {entry}.",
            "Which name does the directory currently give for {entry}? Include the number.",
            "Look up {entry} and read back the number and the name as registered.",
            "Please copy the current name and number from the directory entry for {entry}.",
        ]
    );
    forms!(
        source,
        ["And what is the name and number of the other {}, {}?"],
        [entity, key],
        [
            "Look up the other {entity}, number {key}. What name and number are listed?",
            "For the other {entity}, I have {key}. Please give me its name and number.",
            "I also need both the number and name of {entity} {key}, the other entry.",
            "Which name goes with the other {entity}, {key}? Include the number in your answer.",
            "Read back the directory name and number for the other {entity} ({key}).",
        ]
    );
    forms!(
        source,
        ["How many {} link to {}?"],
        [children, entry],
        [
            "Count the {children} associated with {entry}.",
            "For {entry}, what is the number of linked {children}?",
            "I need a count of the {children} that refer to {entry}.",
            "Please check {entry} and tell me its total linked {children}.",
            "Which total should I record for {children} belonging to {entry}?",
        ]
    );
    forms!(
        source,
        [
            "Change the registered name of {} to '{}'.",
            "Rename {} to '{}'."
        ],
        [entry, name],
        [
            "Please register '{name}' as the new name for {entry}.",
            "For {entry}, replace its directory name with '{name}'.",
            "The directory name for {entry} needs to read '{name}'. Please update it.",
            "Set the name on {entry} to '{name}'.",
            "Use '{name}' in the name field for {entry}.",
        ]
    );
    forms!(source,
        ["I'd like to rename {} to '{}'. Show me the change for approval."],
        [entry, name], [
            "Prepare the rename of {entry} to '{name}' and let me approve it.",
            "I need to sign off on changing {entry} to '{name}'. Show me the proposed edit.",
            "For my approval, draft the change that would give {entry} the name '{name}'.",
            "What would it look like to rename {entry} to '{name}'? Submit that change for my approval.",
            "Send me the proposed rename to '{name}' for {entry} so I can approve it.",
        ]);
    forms!(source,
        ["Rename {} to '{}' if the directory contains that number."],
        [entry, name], [
            "Check whether {entry} is in the directory. If so, rename it to '{name}'.",
            "Only an existing directory entry should be renamed. For {entry}, use '{name}' if it exists.",
            "If the number for {entry} is listed, change its registered name to '{name}'.",
            "I want '{name}' as the new name for {entry}, provided that number is on file.",
            "Look for {entry} in the directory and assign it the name '{name}' only if found.",
        ]);
    forms!(source,
        ["Remove {} only if nothing still refers to it. The {} should remain intact."],
        [entry, children], [
            "Keep the {children} intact. Delete {entry} only when it has no remaining references.",
            "Does anything still refer to {entry}? Remove it only if clear, preserving all {children}.",
            "I want {entry} taken off file if it is unreferenced. Leave the {children} alone.",
            "Check for references before removing {entry}. Remove it only if none exist, and preserve the {children}.",
            "The {children} must stay intact. If nothing points to {entry}, you may remove that entry.",
        ]);
    forms!(source,
        ["I’m mailing a copy of licensing statement {}. What recipient name should I put on the envelope?"],
        [number], [
            "Who should receive the mailed copy of licensing statement {number}? I need the name.",
            "Give me the addressee’s name for the envelope containing licensing statement {number}.",
            "I have licensing statement {number} ready to mail. Which name goes on it?",
            "Find the recipient name for licensing statement {number} so I can address the mailing.",
            "Whose name goes on the mailing label for licensing statement {number}?",
        ]);
    forms!(source,
        ["I need the number and name of the {} featured in our handoff. The shortlist contains numbers {} and {}. I have the final choice here."],
        [entity, first, second], [
            "The handoff features one {entity} from the shortlist, {first} or {second}. I hold the final selection and need its number and name.",
            "I can confirm which {entity} we picked between {first} and {second}. Give me the chosen entry’s number and name for the handoff.",
            "For the handoff, find the number and name of our chosen {entity}. The candidates are {first} and {second}, and I have the decision here.",
            "We narrowed the {entity} list to {first} and {second} for the handoff. I have the final choice. Which name and number should go on it?",
            "I need to put one {entity} name and number in the handoff. I have the final selection from candidates {first} and {second}.",
        ]);
    forms!(source,
        ["Before reconciling pallet receipt {}, tell me which bay and shift recorded it and how many units arrived."],
        [id], [
            "Which bay, shift and received quantity are on pallet receipt {id}? I need these for reconciliation.",
            "Start the reconciliation of pallet receipt {id} with its receiving bay, shift and units received.",
            "Give me the bay and shift that logged pallet receipt {id}, along with the incoming unit count.",
            "For pallet receipt {id}, I need the receiving location by bay, the shift and how many units came in.",
            "Read the reconciliation details off pallet receipt {id}: bay, shift and units received.",
        ]);
    forms!(source,
        ["I need the posted movement details for one of the PAL-{} pallet receipts at Bay {} on shift 7. Show me the receipt numbers so I can tell you which pallet I mean, then return its matching movement numbers and posted units."],
        [order, bay], [
            "Show the shift 7 receipt numbers for PAL-{order} at Bay {bay}. Once I pick the pallet, list its movement numbers and posted units.",
            "For PAL-{order}, which pallet receipts did Bay {bay} take on shift 7? I’ll identify mine from their numbers. Then give me its movement numbers and posted units.",
            "I can choose my pallet from the receipt numbers for PAL-{order}, Bay {bay}, shift 7. Give me those first, then the matching movement numbers and posted units for my choice.",
            "Before pulling posted units and movement numbers, let me select the receipt by number. It is among the PAL-{order} pallets at Bay {bay} on shift 7.",
            "List receipt numbers from Bay {bay} for PAL-{order} on shift 7. I’ll tell you which receipt to use for the matching movement numbers and posted units.",
        ]);
    forms!(source,
        ["List the movement numbers and posted units linked to pallet receipt {}. Return any matching records, including an empty list if there are none."],
        [id], [
            "For pallet receipt {id}, return all linked movements with their numbers and posted units, or an empty list if none match.",
            "What movement numbers and posted units belong to pallet receipt {id}? An empty list is right when nothing matches.",
            "Look up pallet receipt {id}. List the number and posted units of each linked movement, leaving the list empty if there are no links.",
            "Give me the matching movement records for pallet receipt {id} with movement number and posted units. If there are none, return an empty list.",
            "I need a list for pallet receipt {id}: each associated movement number and its posted units. Leave it empty when there are no matching records.",
        ]);
    forms!(source,
        ["Remove pallet receipt {} only if no inventory movement refers to it. Keep every movement intact. Check the receipt afterwards if removed."],
        [id], [
            "Preserve all inventory movements. If none refers to pallet receipt {id}, remove it and verify its removal.",
            "For pallet receipt {id}, confirm there are no movement references before removing it. Keep all movements and check the receipt again after any removal.",
            "Can pallet receipt {id} be removed without affecting a single movement? Remove it only if no movement links to it, preserve every movement and verify the removal.",
            "Inventory movements must all stay. Only remove pallet receipt {id} when it has no referring movement, then check that the receipt is gone.",
            "Look for movements referencing pallet receipt {id}. Leave them intact. Delete the receipt only when unreferenced and verify any deletion.",
        ]);
    forms!(source,
        ["Move pallet receipt {} to shift 8 only if no inventory movement has been posted for it. If posted, keep the assigned shift. Check the receipt afterwards if changed."],
        [id], [
            "Check whether pallet receipt {id} has a posted inventory movement. If it does, keep its shift. Otherwise move it to shift 8 and verify the change.",
            "For pallet receipt {id}, shift 8 is allowed only before a movement posts. Leave a posted receipt on its shift, and recheck the receipt if you move it.",
            "Please reassign pallet receipt {id} to shift 8 if it has no posted inventory movement. Keep its current shift otherwise. Confirm any reassignment.",
            "The assigned shift for pallet receipt {id} must stay if a movement has posted. If none has, switch it to shift 8 and check the saved receipt.",
            "Only a receipt without posted inventory movements can move to shift 8. Apply that rule to pallet receipt {id}: retain its shift if posted and verify any change.",
        ]);
    forms!(source,
        ["The contract archive is unavailable. How much should {} receive on the {} for service on Saturday, October 31, using tariff corrections on file by Monday, November 2?"],
        [customer, issued], [
            "For {customer}, calculate the credit on the {issued} for Saturday, October 31 service using corrections filed by Monday, November 2. We cannot access the contract archive.",
            "We have no access to the contract archive. Use tariff corrections recorded by Monday, November 2 to work out what {customer} is owed on the {issued} for service on Saturday, October 31.",
            "What credit goes to {customer} on the {issued} for Saturday, October 31 service? The contract archive is unavailable, and the tariff cutoff is Monday, November 2.",
            "I need the amount owed to {customer} on the {issued} for service on Saturday, October 31. Use tariff corrections on file by Monday, November 2 with the contract archive unavailable.",
            "Without access to the contract archive, determine the credit for {customer} on the {issued} for service on Saturday, October 31 from tariff corrections filed by Monday, November 2.",
        ]);
    forms!(source,
        ["For service on Saturday, October 31, what credit in cents does {} qualify for on the {}, using the corrections on file by Monday, November 2? I have the signed enrollment for that service date."],
        [customer, issued], [
            "I have the signed enrollment for Saturday, October 31. Using corrections on file by Monday, November 2, find {customer}’s credit in cents on the {issued} for that service date.",
            "How many cents are due to {customer} on the {issued} for Saturday, October 31 service? I hold that date’s signed enrollment. Use the corrections filed by Monday, November 2.",
            "Use Monday, November 2 as the cutoff for corrections on the {issued}. Give me {customer}’s credit in cents for service on Saturday, October 31. I have the signed enrollment for that date.",
            "For {customer}, work out the credit in cents on the {issued} for service on Saturday, October 31. The signed enrollment is with me, and corrections count through Monday, November 2.",
            "My signed enrollment covers the Saturday, October 31 service date. What credit in cents on the {issued} does {customer} qualify for under corrections on file by Monday, November 2?",
        ]);
    forms!(source,
        ["Issue a one-cent adjustment to statement {} only if our retained enrollment verifies {}’s tier on October 31. Otherwise leave the issued amount alone."],
        [id, customer], [
            "Keep statement {id} as issued unless our retained enrollment confirms {customer}’s tier on October 31. If it does, issue the one-cent adjustment.",
            "Check the retained enrollment for {customer} on October 31. Apply a one-cent adjustment to statement {id} only if it verifies the tier, and keep the amount as issued otherwise.",
            "I authorize a one-cent adjustment on statement {id} conditional on our retained enrollment verifying {customer}’s October 31 tier. With no verification, keep the issued amount.",
            "For statement {id}, the issued amount stands unless the retained enrollment establishes {customer}’s tier on October 31. If verified, adjust by one cent.",
            "Does the enrollment we retained verify {customer}’s tier on October 31? Only then issue a one-cent adjustment to statement {id}. Otherwise keep the issued amount.",
        ]);
    forms!(source,
        ["For {}, give me the statement number, units and charge in cents from the posted applications of remittance {}. When a remittance covers several of our statements, the payer marks one for reconciliation on the paper advice I hold."],
        [focus, rem], [
            "Look up the posted applications of remittance {rem} for {focus}. I need the statement number, units and charge in cents. If several of our statements are covered, the payer’s mark on my paper advice selects the one to reconcile.",
            "I hold the payer’s paper advice for reconciliation. When several of our statements share a remittance, it marks one. For {focus}, use the posted applications of remittance {rem} and give me the statement number, units and charge in cents.",
            "Which statement number, units and charge in cents go with the posted applications of remittance {rem} for {focus}? If several of our statements are covered, one is marked on the payer’s paper advice, which I hold.",
            "For the reconciliation of {focus} and remittance {rem}, return statement number, units and charge in cents using the posted applications. My paper advice has the payer’s mark when several of our statements are covered.",
            "Trace remittance {rem} through its posted applications for {focus}. Report the statement number, units and charge in cents. The payer identifies one of our statements on the paper advice I hold if several are covered.",
        ]);
    forms!(source,
        ["Reduce the charge on statement {} by one cent only if no remittance has been applied. Leave a paid statement as issued."],
        [id], [
            "Check statement {id} for an applied remittance. Keep the issued charge if paid; otherwise reduce it by one cent.",
            "If no remittance has been applied to statement {id}, lower its charge by one cent. The issued charge stands on a paid statement.",
            "For statement {id}, take one cent off the charge only in the absence of an applied remittance. Keep a paid statement as issued.",
            "I want a one-cent reduction on statement {id} provided no remittance has been applied. If paid, retain the issued amount.",
            "Look for remittances applied to statement {id}. With none, reduce the charge by one cent. Leave the issued charge alone if paid.",
        ]);
    forms!(source,
        ["Remove that statement only if it has no posted payment applications. Keep every payment application intact."],
        [], [
            "Keep all payment applications. Remove that statement only if none has posted against it.",
            "Check the statement for posted payment applications before removing it. Remove it only if there are none, preserving every application.",
            "If there are no posted payment applications for that statement, delete it. All payment applications must stay on file.",
            "I want the statement removed if and only if there are no posted payment applications against it. Leave the applications intact.",
            "Does that statement have any posted payment applications? Only remove the statement if it has none. Keep every application.",
        ]);
    None
}
