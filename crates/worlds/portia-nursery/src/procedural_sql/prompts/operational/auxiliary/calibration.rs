pub(super) mod localized;
pub(crate) use localized::directory_training_copy;
pub(super) fn forms(source: &str, ipc: bool) -> Option<Vec<String>> {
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
        ], ipc, [
            "Retrieve the directory number and currently registered name for {entry}.",
            "Read {entry}. Output its number and current registered name.",
            "Resolve {entry} to the number and name on file.",
            "Report the registered name and identifying number from the current record for {entry}.",
            "Locate {entry} in the directory and return the number/name pair.",
            "Match {entry} in the current directory. Return the registered name together with the number.",
        ]);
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
        ],
        ipc,
        [
            "Resolve the other {entity}, {key}, to its name and number.",
            "Retrieve the directory number and name of the other {entity} identified by {key}.",
            "Report the name plus number for the other {entity} ({key}).",
            "Look up the second {entity} by {key}. Output its name and number.",
            "Return both directory fields for the other {entity} at {key}: name and number.",
            "Identify the other {entity} by {key} and retrieve its directory name and number.",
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
        ],
        ipc,
        [
            "Count {children} associated with {entry}.",
            "Return the number of {children} referring to {entry}.",
            "Calculate the linked {children} count for {entry}.",
            "Restrict the {children} count to records linked to {entry}.",
            "Report how many {children} belong to {entry}.",
            "Evaluate the total number of {children} linked to {entry}.",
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
        ],
        ipc,
        [
            "Update the registered name on {entry} to '{name}'.",
            "Set the directory name for {entry} to '{name}'.",
            "Assign '{name}' as the new registered name of {entry}.",
            "Apply the name change to {entry}, using '{name}'.",
            "Rename the directory entry for {entry} to '{name}'.",
            "Use '{name}' as the replacement directory name for {entry}.",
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
        ], ipc, [
            "Prepare the rename of {entry} to '{name}' for operator approval.",
            "Submit the proposed name change for {entry} to '{name}' for approval.",
            "Stage '{name}' as the new name of {entry}. Present the change for approval.",
            "Produce an approval request for renaming {entry} to '{name}'.",
            "Draft the change to '{name}' on {entry} and request approval.",
            "Generate the rename of {entry} to '{name}' and present it to the requester for approval.",
        ]);
    forms!(source,
        ["Rename {} to '{}' if the directory contains that number."],
        [entry, name], [
            "Check whether {entry} is in the directory. If so, rename it to '{name}'.",
            "Only an existing directory entry should be renamed. For {entry}, use '{name}' if it exists.",
            "If the number for {entry} is listed, change its registered name to '{name}'.",
            "I want '{name}' as the new name for {entry}, provided that number is on file.",
            "Look for {entry} in the directory and assign it the name '{name}' only if found.",
        ], ipc, [
            "Rename {entry} to '{name}' only when that number exists in the directory.",
            "Check for {entry} in the directory before assigning '{name}'. Rename only on a match.",
            "If {entry} is present, update its name to '{name}'.",
            "Apply the name '{name}' to {entry} subject to a directory-number existence check.",
            "Locate {entry} by number. Assign '{name}' only to a matching entry.",
            "Modify the name on {entry} to '{name}' conditional on finding that directory number.",
        ]);
    forms!(source,
        ["Remove {} only if nothing still refers to it. The {} should remain intact."],
        [entry, children], [
            "Keep the {children} intact. Delete {entry} only when it has no remaining references.",
            "Does anything still refer to {entry}? Remove it only if clear, preserving all {children}.",
            "I want {entry} taken off file if it is unreferenced. Leave the {children} alone.",
            "Check for references before removing {entry}. Remove it only if none exist, and preserve the {children}.",
            "The {children} must stay intact. If nothing points to {entry}, you may remove that entry.",
        ], ipc, [
            "Delete {entry} only if unreferenced. Preserve all {children}.",
            "Check incoming references to {entry}. Remove only when none exist and retain every {children} record.",
            "Preserve the {children}. Remove {entry} if no record still points to it.",
            "Condition removal of {entry} on zero references. Leave {children} intact.",
            "Inspect references before deleting {entry}. Permit deletion only if none exist, without modifying the {children}.",
            "Retain all {children}. If {entry} has no incoming references, remove it.",
        ]);
    forms!(source,
        ["I’m mailing a copy of licensing statement {}. What recipient name should I put on the envelope?"],
        [number], [
            "Who should receive the mailed copy of licensing statement {number}? I need the name.",
            "Give me the addressee’s name for the envelope containing licensing statement {number}.",
            "I have licensing statement {number} ready to mail. Which name goes on it?",
            "Find the recipient name for licensing statement {number} so I can address the mailing.",
            "Whose name goes on the mailing label for licensing statement {number}?",
        ], ipc, [
            "Resolve licensing statement {number} to the recipient name for mailing.",
            "Return the mailing addressee for licensing statement {number}.",
            "Retrieve the recipient name to address the envelope for licensing statement {number}.",
            "Identify the recipient for a mailed copy of licensing statement {number}. Output the name.",
            "Look up licensing statement {number} and report its mailing recipient by name.",
            "Determine the name to use on the envelope for licensing statement {number}.",
        ]);
    forms!(source,
        ["I need the number and name of the {} featured in our handoff. The shortlist contains numbers {} and {}. I have the final choice here."],
        [entity, first, second], [
            "The handoff features one {entity} from the shortlist, {first} or {second}. I hold the final selection and need its number and name.",
            "I can confirm which {entity} we picked between {first} and {second}. Give me the chosen entry’s number and name for the handoff.",
            "For the handoff, find the number and name of our chosen {entity}. The candidates are {first} and {second}, and I have the decision here.",
            "We narrowed the {entity} list to {first} and {second} for the handoff. I have the final choice. Which name and number should go on it?",
            "I need to put one {entity} name and number in the handoff. I have the final selection from candidates {first} and {second}.",
        ], ipc, [
            "Resolve the handoff {entity} from shortlisted numbers {first} and {second} with the operator, who holds the final choice. Report its number and name.",
            "Obtain the operator’s final selection of {entity} for the handoff from {first} and {second}. Return the selected number and name.",
            "For the handoff, report the selected {entity} name and number. The operator has the decision between {first} and {second}.",
            "The operator holds the final {entity} choice between numbers {first} and {second}. Identify that selection for the handoff and return number plus name.",
            "Use the operator’s final choice among {entity} numbers {first} and {second} for the handoff. Provide the chosen number and name.",
            "Obtain the requester’s final {entity} selection for the handoff from numbers {first} and {second}. Output number and name.",
        ]);
    forms!(source,
        ["Before reconciling pallet receipt {}, tell me which bay and shift recorded it and how many units arrived."],
        [id], [
            "Which bay, shift and received quantity are on pallet receipt {id}? I need these for reconciliation.",
            "Start the reconciliation of pallet receipt {id} with its receiving bay, shift and units received.",
            "Give me the bay and shift that logged pallet receipt {id}, along with the incoming unit count.",
            "For pallet receipt {id}, I need the receiving location by bay, the shift and how many units came in.",
            "Read the reconciliation details off pallet receipt {id}: bay, shift and units received.",
        ], ipc, [
            "Retrieve the receiving bay, shift and unit count for pallet receipt {id} before reconciliation.",
            "Report where and on which shift pallet receipt {id} arrived, including bay and units received.",
            "Prepare receipt {id} for pallet reconciliation. Return bay, recording shift and received units.",
            "Read pallet receipt {id}. Extract bay, shift and incoming unit quantity.",
            "Identify the bay and shift recording pallet receipt {id} and report the quantity received in units.",
            "For pallet receipt {id}, report the bay of receipt, recording shift and quantity received in units for reconciliation.",
        ]);
    forms!(source,
        ["I need the posted movement details for one of the PAL-{} pallet receipts at Bay {} on shift 7. Show me the receipt numbers so I can tell you which pallet I mean, then return its matching movement numbers and posted units."],
        [order, bay], [
            "Show the shift 7 receipt numbers for PAL-{order} at Bay {bay}. Once I pick the pallet, list its movement numbers and posted units.",
            "For PAL-{order}, which pallet receipts did Bay {bay} take on shift 7? I’ll identify mine from their numbers. Then give me its movement numbers and posted units.",
            "I can choose my pallet from the receipt numbers for PAL-{order}, Bay {bay}, shift 7. Give me those first, then the matching movement numbers and posted units for my choice.",
            "Before pulling posted units and movement numbers, let me select the receipt by number. It is among the PAL-{order} pallets at Bay {bay} on shift 7.",
            "List receipt numbers from Bay {bay} for PAL-{order} on shift 7. I’ll tell you which receipt to use for the matching movement numbers and posted units.",
        ], ipc, [
            "List PAL-{order} receipt numbers at Bay {bay} on shift 7 for operator selection. Return movement numbers and posted units for the selected pallet.",
            "Resolve the operator’s pallet among PAL-{order} receipts at Bay {bay} on shift 7. Present candidate receipt numbers before reporting its movement numbers and posted units.",
            "Return receipt numbers for PAL-{order}, Bay {bay}, shift 7. After the operator chooses, list linked movement numbers and posted units for that receipt.",
            "Identify possible pallet receipts for PAL-{order} at Bay {bay} on shift 7 by number. Obtain the operator’s choice and return its matching movement numbers and posted units.",
            "For PAL-{order} at Bay {bay} on shift 7, report the receipt numbers, accept the operator’s selection, then deliver matching movement numbers and posted units.",
            "Select candidate receipts by PAL-{order}, Bay {bay} and shift 7. Present their numbers for operator choice, then return linked movement numbers and posted units for that pallet.",
        ]);
    forms!(source,
        ["List the movement numbers and posted units linked to pallet receipt {}. Return any matching records, including an empty list if there are none."],
        [id], [
            "For pallet receipt {id}, return all linked movements with their numbers and posted units, or an empty list if none match.",
            "What movement numbers and posted units belong to pallet receipt {id}? An empty list is right when nothing matches.",
            "Look up pallet receipt {id}. List the number and posted units of each linked movement, leaving the list empty if there are no links.",
            "Give me the matching movement records for pallet receipt {id} with movement number and posted units. If there are none, return an empty list.",
            "I need a list for pallet receipt {id}: each associated movement number and its posted units. Leave it empty when there are no matching records.",
        ], ipc, [
            "Retrieve every linked movement number and posted units for pallet receipt {id}. Return an empty list on no matches.",
            "For pallet receipt {id}, report matching movement numbers and posted quantities in units. An empty list represents no matching movement.",
            "Filter movements to pallet receipt {id}. Output movement numbers and posted units, including an empty list when no records match.",
            "Collect the movement number and posted units of each match to pallet receipt {id}. Return an empty list if none exist.",
            "Resolve pallet receipt {id} to its linked movements. Deliver all numbers and posted units or an empty list.",
            "Enumerate movement numbers and posted units attached to pallet receipt {id}; if nothing matches, output an empty list.",
        ]);
    forms!(source,
        ["Remove pallet receipt {} only if no inventory movement refers to it. Keep every movement intact. Check the receipt afterwards if removed."],
        [id], [
            "Preserve all inventory movements. If none refers to pallet receipt {id}, remove it and verify its removal.",
            "For pallet receipt {id}, confirm there are no movement references before removing it. Keep all movements and check the receipt again after any removal.",
            "Can pallet receipt {id} be removed without affecting a single movement? Remove it only if no movement links to it, preserve every movement and verify the removal.",
            "Inventory movements must all stay. Only remove pallet receipt {id} when it has no referring movement, then check that the receipt is gone.",
            "Look for movements referencing pallet receipt {id}. Leave them intact. Delete the receipt only when unreferenced and verify any deletion.",
        ], ipc, [
            "Remove pallet receipt {id} only when no inventory movement refers to it. Preserve all movements and verify any removal.",
            "Check movement references to pallet receipt {id}. If none exist, delete the receipt and verify removal. Retain every movement.",
            "Condition deletion of pallet receipt {id} on the absence of inventory movement references. Keep movements intact and check after deletion.",
            "Retain all inventory movements. Remove and recheck pallet receipt {id} only if none refer to it.",
            "Inspect the inventory links for pallet receipt {id}. Delete only an unreferenced receipt, preserve all movements and verify the result if removed.",
            "Verify that no inventory movement refers to pallet receipt {id} before deletion. Delete only if clear, preserve all movements and recheck any removed receipt.",
        ]);
    forms!(source,
        ["Move pallet receipt {} to shift 8 only if no inventory movement has been posted for it. If posted, keep the assigned shift. Check the receipt afterwards if changed."],
        [id], [
            "Check whether pallet receipt {id} has a posted inventory movement. If it does, keep its shift. Otherwise move it to shift 8 and verify the change.",
            "For pallet receipt {id}, shift 8 is allowed only before a movement posts. Leave a posted receipt on its shift, and recheck the receipt if you move it.",
            "Please reassign pallet receipt {id} to shift 8 if it has no posted inventory movement. Keep its current shift otherwise. Confirm any reassignment.",
            "The assigned shift for pallet receipt {id} must stay if a movement has posted. If none has, switch it to shift 8 and check the saved receipt.",
            "Only a receipt without posted inventory movements can move to shift 8. Apply that rule to pallet receipt {id}: retain its shift if posted and verify any change.",
        ], ipc, [
            "Assign pallet receipt {id} to shift 8 if it has no posted inventory movement. Otherwise retain its shift. Verify any change.",
            "Check postings for pallet receipt {id}. Preserve the assigned shift when posted; otherwise move to shift 8 and verify.",
            "Reassign pallet receipt {id} to shift 8 only in the absence of posted inventory movements. Keep a posted receipt unchanged and recheck any reassignment.",
            "Retain the current shift for pallet receipt {id} if a movement has posted. With no postings, change to shift 8 and verify the receipt.",
            "Inspect movement postings before moving pallet receipt {id} to shift 8. Move only if none exist, verify if moved and preserve the assigned shift otherwise.",
            "For pallet receipt {id}, inspect posted inventory movements. With none, apply shift 8 and recheck the receipt. Otherwise retain its shift.",
        ]);
    forms!(source,
        ["The contract archive is unavailable. How much should {} receive on the {} for service on Saturday, October 31, using tariff corrections on file by Monday, November 2?"],
        [customer, issued], [
            "For {customer}, calculate the credit on the {issued} for Saturday, October 31 service using corrections filed by Monday, November 2. We cannot access the contract archive.",
            "We have no access to the contract archive. Use tariff corrections recorded by Monday, November 2 to work out what {customer} is owed on the {issued} for service on Saturday, October 31.",
            "What credit goes to {customer} on the {issued} for Saturday, October 31 service? The contract archive is unavailable, and the tariff cutoff is Monday, November 2.",
            "I need the amount owed to {customer} on the {issued} for service on Saturday, October 31. Use tariff corrections on file by Monday, November 2 with the contract archive unavailable.",
            "Without access to the contract archive, determine the credit for {customer} on the {issued} for service on Saturday, October 31 from tariff corrections filed by Monday, November 2.",
        ], ipc, [
            "Determine the credit due to {customer} on the {issued} for Saturday, October 31 service. Apply tariff corrections filed through Monday, November 2. The contract archive is unavailable.",
            "Reconcile {customer}’s {issued} for service on Saturday, October 31 using tariff corrections on file by Monday, November 2. Report credit due with the contract archive unavailable.",
            "Compute the amount payable to {customer} on the {issued} for service on Saturday, October 31 under tariff corrections recorded by Monday, November 2. Contract archives are unavailable.",
            "Evaluate the credit on the {issued} for {customer}, using Saturday, October 31 as the service date and Monday, November 2 as the tariff correction cutoff. The contract archive is unavailable.",
            "Use tariff corrections on file by Monday, November 2 to resolve the credit due to {customer} on the {issued} for Saturday, October 31 service. The contract archive cannot be accessed.",
            "Return the credit amount for {customer} on the {issued} for Saturday, October 31 service under tariff corrections retained by Monday, November 2. The contract archive is unavailable.",
        ]);
    forms!(source,
        ["For service on Saturday, October 31, what credit in cents does {} qualify for on the {}, using the corrections on file by Monday, November 2? I have the signed enrollment for that service date."],
        [customer, issued], [
            "I have the signed enrollment for Saturday, October 31. Using corrections on file by Monday, November 2, find {customer}’s credit in cents on the {issued} for that service date.",
            "How many cents are due to {customer} on the {issued} for Saturday, October 31 service? I hold that date’s signed enrollment. Use the corrections filed by Monday, November 2.",
            "Use Monday, November 2 as the cutoff for corrections on the {issued}. Give me {customer}’s credit in cents for service on Saturday, October 31. I have the signed enrollment for that date.",
            "For {customer}, work out the credit in cents on the {issued} for service on Saturday, October 31. The signed enrollment is with me, and corrections count through Monday, November 2.",
            "My signed enrollment covers the Saturday, October 31 service date. What credit in cents on the {issued} does {customer} qualify for under corrections on file by Monday, November 2?",
        ], ipc, [
            "Calculate {customer}’s credit in cents on the {issued} for service on Saturday, October 31. Apply corrections filed by Monday, November 2. The operator holds the signed enrollment for that service date.",
            "Return the credit in cents for {customer} on the {issued} using Saturday, October 31 service and corrections on file by Monday, November 2. The signed enrollment for the service date is with the operator.",
            "For {customer}, reconcile the {issued} for Saturday, October 31 service in cents against corrections recorded by Monday, November 2. The operator has the signed enrollment for the service date.",
            "Determine the credit due on the {issued} for {customer} in cents. Use Saturday, October 31 service and Monday, November 2 as the correction cutoff. Signed enrollment for that date is held by the operator.",
            "Apply corrections on file by Monday, November 2 to {customer}’s {issued} for Saturday, October 31 service. Report the credit in cents. The operator holds the relevant signed enrollment.",
            "Determine the credit in cents for {customer} on the {issued}, applying corrections filed by Monday, November 2 to service on Saturday, October 31. The requester holds the signed enrollment for that date.",
        ]);
    forms!(source,
        ["Issue a one-cent adjustment to statement {} only if our retained enrollment verifies {}’s tier on October 31. Otherwise leave the issued amount alone."],
        [id, customer], [
            "Keep statement {id} as issued unless our retained enrollment confirms {customer}’s tier on October 31. If it does, issue the one-cent adjustment.",
            "Check the retained enrollment for {customer} on October 31. Apply a one-cent adjustment to statement {id} only if it verifies the tier, and keep the amount as issued otherwise.",
            "I authorize a one-cent adjustment on statement {id} conditional on our retained enrollment verifying {customer}’s October 31 tier. With no verification, keep the issued amount.",
            "For statement {id}, the issued amount stands unless the retained enrollment establishes {customer}’s tier on October 31. If verified, adjust by one cent.",
            "Does the enrollment we retained verify {customer}’s tier on October 31? Only then issue a one-cent adjustment to statement {id}. Otherwise keep the issued amount.",
        ], ipc, [
            "Apply a one-cent adjustment to statement {id} only if retained enrollment verifies {customer}’s tier on October 31. Otherwise preserve the issued amount.",
            "Confirm {customer}’s October 31 tier from retained enrollment before issuing the one-cent adjustment to statement {id}. Keep the amount as issued unless verified.",
            "For statement {id}, condition the one-cent adjustment on retained verification of {customer}’s October 31 enrollment tier. Preserve the issue amount otherwise.",
            "Verify {customer}’s tier on October 31 using retained enrollment. Adjust statement {id} by one cent only upon verification. Otherwise retain the issued amount.",
            "Retain the issued amount on statement {id} unless the retained enrollment confirms {customer}’s October 31 tier. Apply the one-cent adjustment when confirmed.",
            "Keep statement {id} at the issued amount unless the retained enrollment establishes {customer}’s tier on October 31. On verification, issue a one-cent adjustment.",
        ]);
    forms!(source,
        ["For {}, give me the statement number, units and charge in cents from the posted applications of remittance {}. When a remittance covers several of our statements, the payer marks one for reconciliation on the paper advice I hold."],
        [focus, rem], [
            "Look up the posted applications of remittance {rem} for {focus}. I need the statement number, units and charge in cents. If several of our statements are covered, the payer’s mark on my paper advice selects the one to reconcile.",
            "I hold the payer’s paper advice for reconciliation. When several of our statements share a remittance, it marks one. For {focus}, use the posted applications of remittance {rem} and give me the statement number, units and charge in cents.",
            "Which statement number, units and charge in cents go with the posted applications of remittance {rem} for {focus}? If several of our statements are covered, one is marked on the payer’s paper advice, which I hold.",
            "For the reconciliation of {focus} and remittance {rem}, return statement number, units and charge in cents using the posted applications. My paper advice has the payer’s mark when several of our statements are covered.",
            "Trace remittance {rem} through its posted applications for {focus}. Report the statement number, units and charge in cents. The payer identifies one of our statements on the paper advice I hold if several are covered.",
        ], ipc, [
            "Trace posted applications of remittance {rem} for {focus}. Return statement number, units and charge in cents. If several statements are covered, use the payer’s selection on the operator’s paper advice.",
            "For {focus}, resolve remittance {rem} from posted applications. Return statement number, units and charge in cents. The operator holds the payer-marked paper advice for reconciling one of several covered statements.",
            "Identify the statement from posted remittance {rem} applications for {focus} and report number, units and charge in cents. For multiple covered statements, the payer marks one on the paper advice held by the operator.",
            "Reconcile {focus} against the posted applications of remittance {rem}. Output statement number, units and charge in cents. If several statements qualify, the operator holds the payer’s paper advice identifying one.",
            "Read posted applications of remittance {rem} for {focus}. Report the statement number, units and charge in cents for reconciliation. When multiple statements are covered, the operator holds the paper advice with the payer’s mark.",
            "Identify the statement to reconcile for {focus} from posted applications of remittance {rem}. Return its number, units and charge in cents. If several statements are covered, the requester holds the payer-marked paper advice specifying one.",
        ]);
    forms!(source,
        ["Reduce the charge on statement {} by one cent only if no remittance has been applied. Leave a paid statement as issued."],
        [id], [
            "Check statement {id} for an applied remittance. Keep the issued charge if paid; otherwise reduce it by one cent.",
            "If no remittance has been applied to statement {id}, lower its charge by one cent. The issued charge stands on a paid statement.",
            "For statement {id}, take one cent off the charge only in the absence of an applied remittance. Keep a paid statement as issued.",
            "I want a one-cent reduction on statement {id} provided no remittance has been applied. If paid, retain the issued amount.",
            "Look for remittances applied to statement {id}. With none, reduce the charge by one cent. Leave the issued charge alone if paid.",
        ], ipc, [
            "Reduce the charge on statement {id} by one cent only in the absence of an applied remittance. Keep paid statements as issued.",
            "Check statement {id} for remittances. If none have been applied, decrease the charge by one cent. Otherwise preserve the issued charge.",
            "Condition a one-cent charge reduction on no remittance having been applied to statement {id}. Retain the issued amount if paid.",
            "For statement {id}, retain the charge when paid and deduct one cent only if no remittance applies.",
            "Inspect applied remittances on statement {id}. Preserve a paid statement as issued; with none applied, lower its charge by one cent.",
            "Lower the charge on statement {id} by one cent if no remittance has been applied. Preserve the issued amount if paid.",
        ]);
    forms!(source,
        ["Remove that statement only if it has no posted payment applications. Keep every payment application intact."],
        [], [
            "Keep all payment applications. Remove that statement only if none has posted against it.",
            "Check the statement for posted payment applications before removing it. Remove it only if there are none, preserving every application.",
            "If there are no posted payment applications for that statement, delete it. All payment applications must stay on file.",
            "I want the statement removed if and only if there are no posted payment applications against it. Leave the applications intact.",
            "Does that statement have any posted payment applications? Only remove the statement if it has none. Keep every application.",
        ], ipc, [
            "Remove the referenced statement only if it has no posted payment applications. Preserve every application.",
            "Check posted applications before removing that statement. Delete only if none are posted and retain all payment applications.",
            "Keep all payment applications intact. Delete the prior statement only when no posted application refers to it.",
            "Condition removal of the referenced statement on the absence of posted payment applications. Leave every application intact.",
            "Inspect the statement for posted payment applications. Remove it only with no postings and keep all applications on file.",
            "Keep all payment applications on file. Remove that statement only after verifying it has no posted applications.",
        ]);
    None
}
