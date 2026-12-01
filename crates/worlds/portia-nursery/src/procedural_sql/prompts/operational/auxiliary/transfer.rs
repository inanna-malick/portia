pub(super) fn catalog(source: &str) -> Option<Vec<String>> {
    forms!(source,
        ["Victor Stevens called about invoice 201. What issue date and total did we record for that bill?", "Look up invoice 201 for Victor Stevens. Return the issue date and posted total."],
        [], [
            "For Victor Stevens, find invoice 201 and tell me its issue date and posted total.",
            "What date and total are recorded on Victor Stevens’s invoice 201?",
            "I need the issue date alongside the posted total from invoice 201 for Victor Stevens.",
            "Pull up invoice 201 for Victor Stevens. When was it issued, and for what total?",
            "Copy the issue date and recorded total from Victor Stevens’s bill, invoice 201.",
        ]);
    forms!(source,
        ["He wants to check the charges. For invoice 201, how many units were billed and what do the line prices times their quantities add up to, to the nearest cent?", "Reconcile invoice 201 from its items. Return units billed and the sum of unit prices times quantities, rounded to cents."],
        [], [
            "For invoice 201, add up billed quantities and calculate the sum of each line’s unit price times its quantity, rounded to cents.",
            "What do the items on invoice 201 show for total units and extended prices? Sum price times quantity and round the amount to the nearest cent.",
            "Reconcile the items on invoice 201. I need billed units and the combined line amount from quantities times unit prices, to the nearest cent.",
            "Give me two figures for invoice 201: total units billed and item value summed at unit price times quantity, rounded to cents.",
            "Using the lines on invoice 201, report the quantity billed in total and the total of their prices times quantities to the nearest cent.",
        ]);
    forms!(source,
        ["Close out the invoice 201 reconciliation with the posted total and the difference, posted minus itemized, rounded to cents.", "Deliver the reconciliation for invoice 201. Return the posted total and posted minus itemized, rounded to cents."],
        [], [
            "For invoice 201, return the posted total and subtract the itemized total from it. Round the difference to cents.",
            "What is the posted total on invoice 201, and how far above the itemized total does it fall? Give the signed difference to the nearest cent.",
            "I need the invoice 201 reconciliation showing its posted total alongside posted less itemized, rounded to cents.",
            "Take the itemized amount off the posted total for invoice 201. Report the posted total and that difference, rounded to the nearest cent.",
            "Close the books on invoice 201 by giving its posted total and its posted-minus-itemized difference in cents precision.",
        ]);
    forms!(source,
        ["We're changing the desk card for CREATURES SHAKESPEARE. Which loans are still out? Give the loan and copy IDs in loan order.", "Audit outstanding loans of CREATURES SHAKESPEARE. Return loan ID and copy ID, ordered by loan ID."],
        [], [
            "Which copies of CREATURES SHAKESPEARE are still loaned out? List loan ID and copy ID in loan ID order.",
            "For CREATURES SHAKESPEARE, show each outstanding loan and its copy ID sorted by loan ID.",
            "I need the still-open loans on CREATURES SHAKESPEARE. Pair each loan ID with its copy ID, lowest loan ID first.",
            "Prepare the outstanding-loan list for CREATURES SHAKESPEARE with the loan and copy IDs, ordered by loan ID.",
            "Read off the open CREATURES SHAKESPEARE loans in loan ID order, giving both loan and copy IDs.",
        ]);
    forms!(source,
        ["Accounting needs the amount already collected on those still-open CREATURES SHAKESPEARE loans. Give the payment total to the nearest cent.", "Total the payments already collected on still-open CREATURES SHAKESPEARE loans. Round to cents."],
        [], [
            "How much has been collected on CREATURES SHAKESPEARE loans that remain open? Give the total rounded to cents.",
            "For outstanding CREATURES SHAKESPEARE loans, add up the payments received and round the sum to the nearest cent.",
            "I need the payment total for the still-open CREATURES SHAKESPEARE loans, to the nearest cent.",
            "Calculate receipts from loans of CREATURES SHAKESPEARE that are still out, rounded to cents.",
            "Look at the CREATURES SHAKESPEARE loans that have yet to close. What do their collected payments add up to, rounded to cents?",
        ]);
    forms!(source,
        ["Set the replacement charge for CREATURES SHAKESPEARE to 19.99 only if every copy is back. If any are out, keep the existing price and identify the outstanding loans.", "Conditional price update for CREATURES SHAKESPEARE: set the replacement charge to 19.99 only when every copy is back. Otherwise hold and report the outstanding loans."],
        [], [
            "Check whether every copy of CREATURES SHAKESPEARE is back. If so, set its replacement charge to 19.99. If any are still out, keep the charge and list the outstanding loans.",
            "Only when all copies of CREATURES SHAKESPEARE have returned may the replacement charge become 19.99. Otherwise retain the existing charge and identify the open loans.",
            "For CREATURES SHAKESPEARE, set a 19.99 replacement charge if every copy is in. With any copy outstanding, leave the price alone and report the outstanding loans.",
            "I want the replacement charge for CREATURES SHAKESPEARE changed to 19.99 once all copies are back. If any are out, hold the price and name the outstanding loans.",
            "Keep the current replacement charge and identify outstanding loans if any copies of CREATURES SHAKESPEARE are out. If every copy is back, set the charge to 19.99.",
        ]);
    forms!(source,
        ["I'm preparing the artist card for {}. Which album titles are in this catalog? Return titles alphabetically.", "List the {} catalog albums, alphabetically by title."],
        [artist], [
            "List every catalog album by {artist} in alphabetical title order.",
            "Which albums does the catalog have for {artist}? Give me the titles alphabetically.",
            "For {artist}, prepare an alphabetized list of the catalog’s album titles.",
            "I need album titles for {artist}, sorted alphabetically from this catalog.",
            "Put the titles of all cataloged albums by {artist} in alphabetical order.",
        ]);
    forms!(source,
        ["The producer chose {} from that card. Give me the first three track names in catalog ID order for the sleeve proof.", "Extract the first three track names for {} in catalog ID order."],
        [album], [
            "List the names of the first three tracks on {album} by catalog ID.",
            "For {album}, take the three tracks with the lowest catalog IDs and give their names in ID order.",
            "Which three track names come first for {album} when sorted by catalog ID?",
            "I need a list in catalog ID order of the first three track names from {album}.",
            "Sort the tracks on {album} by catalog ID and tell me the first three names.",
        ]);
    forms!(source,
        ["For the final callout on {}, which track runs longest? Give its name and duration in milliseconds. Break a tie with the lowest track ID.", "Retrieve the longest track on {}. Return its name and milliseconds, resolving a tie by lowest track ID."],
        [album], [
            "Which track on {album} has the longest duration in milliseconds? Give its name and duration, using the lowest track ID to break ties.",
            "Find the longest recording on {album}. I need its name and milliseconds. If tied, take the lowest track ID.",
            "For {album}, return the track name and duration in milliseconds at the top of a longest-first ranking, with lowest track ID first in a tie.",
            "Choose the longest track from {album}, favoring the lowest track ID when durations match. What are its name and running time in milliseconds?",
            "I need the name and milliseconds for the maximum-duration track on {album}. Resolve any tie in favor of the lowest track ID.",
        ]);
    forms!(source,
        ["We need a timing sheet for {}. How many recordings does this album contain, and what is their combined duration in milliseconds?", "Calculate recording count and total milliseconds for {}."],
        [album], [
            "For {album}, return the recording count and the sum of their durations in milliseconds.",
            "How many recordings are on {album}, and how many milliseconds do they run altogether?",
            "Add up the recordings on {album}. I need both their count and their combined running time in milliseconds.",
            "Give me the number of recordings and total playing time in milliseconds for {album}.",
            "Prepare a timing total for {album} showing recording count and aggregate milliseconds.",
        ]);
    forms!(source,
        ["On that same {} sheet, list the three longest recordings with their duration in milliseconds, longest first. Break ties by track ID.", "Rank the three longest recordings on {}. Return name and milliseconds, descending by duration then ascending by track ID."],
        [album], [
            "For {album}, list the three longest recordings by name and milliseconds, descending by duration and then ascending by track ID.",
            "Which three recordings on {album} run longest? Give names and durations in milliseconds, longest first with lower track IDs first in ties.",
            "Rank recordings on {album} by decreasing duration and increasing track ID for ties. Report the top three names and milliseconds.",
            "I need three names with running times in milliseconds from {album}: its longest recordings in descending duration order, ties by lowest track ID.",
            "Take the three longest recordings from {album}. Give each name and milliseconds, starting with the longest and using ascending track ID for ties.",
        ]);
    forms!(source,
        ["Our broadcast clock marks a long cut at strictly over {} milliseconds. How many tracks on {} cross that line?"],
        [limit, album], [
            "How many recordings on {album} exceed {limit} milliseconds?",
            "For {album}, count tracks with a duration strictly greater than {limit} milliseconds.",
            "Taking {limit} milliseconds as the exclusive lower limit, how many tracks on {album} qualify?",
            "Give me the number of tracks on {album} that run longer than {limit} milliseconds.",
            "Count only recordings past {limit} milliseconds on {album}, excluding those exactly at the threshold.",
        ]);
    forms!(source,
        ["Count recordings on {} strictly longer than {} milliseconds."],
        [album, limit], [
            "How many recordings on {album} exceed {limit} milliseconds?",
            "For {album}, count tracks with a duration strictly greater than {limit} milliseconds.",
            "Taking {limit} milliseconds as the exclusive lower limit, how many tracks on {album} qualify?",
            "Give me the number of tracks on {album} that run longer than {limit} milliseconds.",
            "Count only recordings past {limit} milliseconds on {album}, excluding those exactly at the threshold.",
        ]);
    forms!(source,
        ["A sleeve correction came in for recording {}. Show me the catalog ID and current display title before we touch it.", "Inspect recording {}. Return its catalog ID and existing display title."],
        [id], [
            "Before any change, return the catalog ID and current display title of recording {id}.",
            "What ID and display title are currently on file for recording {id}?",
            "For recording {id}, check its existing display title and report it with the catalog ID.",
            "Look up recording {id} and give its catalog ID alongside the title currently displayed.",
            "I need the present catalog details for recording {id}: its ID and display title.",
        ]);
    forms!(source,
        ["I approve the proposed review label for recording {}. Change only its display title to '{}' and verify the saved title.", "Approved correction: update only recording {}'s display title to '{}'. Verify the stored value."],
        [id, title], [
            "The correction is approved. Set only the display title on recording {id} to '{title}', then check the saved title.",
            "For recording {id}, I approve changing just its display title to '{title}'. Verify the title after saving.",
            "Apply the approved title correction to recording {id}. Change only the display title to '{title}' and confirm the stored value.",
            "Use '{title}' as the display title of recording {id}. I approve that change alone. Check the saved title afterward.",
            "I authorize a display-title-only edit for recording {id}: set it to '{title}' and verify what was stored.",
        ]);
    forms!(source,
        ["Before I close the correction, show the saved IDs and titles for recordings {} and {} in ID order so I can compare the adjacent entry.", "Compare catalog IDs {} and {} after the update. Return IDs and saved titles in ID order."],
        [id, next], [
            "Compare recordings {id} and {next} after the change. List their IDs and stored titles in ID order.",
            "For recordings {id} and {next}, what IDs and titles are now saved? Put the lower ID first.",
            "Show me the saved title and ID for each of recordings {id} and {next}, sorted by ID.",
            "Please check the adjacent entries {id} and {next} after the edit and return their IDs and titles in ID order.",
            "I need the post-edit comparison for recordings {id} and {next}: IDs and stored titles, ascending by ID.",
        ]);
    forms!(source,
        ["I'm assembling the {} shelf in this catalog. Which film titles belong on it? List the titles alphabetically.", "List all {} shelf titles alphabetically."],
        [category], [
            "Which film titles are on the {category} shelf? List them alphabetically.",
            "Give me an alphabetized title list for the {category} shelf in this catalog.",
            "For the {category} category, return all film titles in alphabetical order.",
            "I need all titles assigned to the {category} shelf, sorted alphabetically.",
            "Put the catalog’s {category} film titles in alphabetical order for the shelf list.",
        ]);
    forms!(source,
        ["Pull {} from that shelf for the display. Which three credited performers have the lowest actor IDs? Give first and last names in ID order.", "For {}, return the first and last names of the three credited performers with the lowest actor IDs. Keep ID order."],
        [title], [
            "For {title}, list first and last names of the three credited performers with the lowest actor IDs, starting with the lowest ID.",
            "Which three credited performers on {title} come first by actor ID? Give first and last names in that order.",
            "Sort the cast credits on {title} by actor ID. Return the first three performers’ first and last names.",
            "I need three cast credits for {title}: the lowest actor IDs in ascending order, with each performer’s first and last names.",
            "Take the three smallest actor IDs credited in {title} and give their performers’ first and last names in ID order.",
        ]);
    forms!(source,
        ["The display card for {} has space for three performers. How many performers were credited in total?"],
        [title], [
            "The {title} card fits three performers. How many performers does the full credit list contain?",
            "For {title}, give the total credited cast count. The card itself has room for three performers.",
            "How large is the full credited cast of {title}? I can show three performers on the card.",
            "I need the total number of performers credited in {title} for a display with space for three performers.",
            "Count all credited performers for {title}. Only three performers fit on the display card.",
        ]);
    forms!(
        source,
        ["Return the total number of performers credited in {}."],
        [title],
        [
            "Count all the performers credited in {title}.",
            "How many performers does the full cast credit list for {title} contain?",
            "For {title}, give me the credited cast count.",
            "What is the total number of performer credits for {title}?",
            "I need the size of the credited cast for {title}.",
        ]
    );
    forms!(source,
        ["Prepare the desk card for {}. Show its title, running time in minutes and checkout period in days.", "Retrieve the desk-card fields for {}: title, running minutes and checkout days."],
        [title], [
            "For {title}, report the title, playback length in minutes and allowed checkout period in days.",
            "What title, runtime in minutes and rental period in days should go on the desk card for {title}?",
            "Read the catalog entry for {title} and give its title, running minutes and checkout days.",
            "I need the desk-card details for {title}: film title, running time in minutes and checkout duration in days.",
            "Give me the title of {title} alongside its duration in minutes and the number of days it can be checked out.",
        ]);
    forms!(source,
        ["A caller at the desk asks how long {} is. Check which duration the caller needs, then give that one number.", "Resolve which duration the requester needs for {}, then return that duration."],
        [title], [
            "Someone wants to know how long {title} is. Clarify which duration they mean, then report that figure.",
            "For {title}, establish which duration the requester is asking about before giving a single number.",
            "Which duration does the caller want for {title}? Check with them, then give the requested duration.",
            "I have a question about the duration of {title}. Find out which duration I need, then return just that figure.",
            "The desk request asks how long {title} is. Confirm the intended duration before reporting the number.",
        ]);
    forms!(source,
        ["Now find up to three other {} films with at least {} minutes of running time. Exclude {}, list title and minutes, shortest first, then by film ID.", "Find at most three other {} films running at least {} minutes. Exclude {}. Return titles and minutes ordered by length then film ID."],
        [rating, minutes, title], [
            "Exclude {title} and find up to three other {rating} titles that run at least {minutes} minutes. Return title and minutes in increasing runtime order, then by film ID.",
            "Of the {rating} films other than {title} with runtimes of {minutes} minutes or more, give up to three titles and minutes, shortest first with film ID breaking ties.",
            "I need at most three alternatives to {title}, all rated {rating} and at least {minutes} minutes long. List title and runtime in minutes, ascending by runtime then film ID.",
            "Filter {rating} films to at least {minutes} minutes, leaving out {title}. Sort by increasing length and film ID and return the first three, or fewer, with titles and minutes.",
            "Which other {rating} titles run {minutes} minutes or longer? Exclude {title} and give at most three with minutes, increasing by length and then film ID.",
        ]);
    forms!(source,
        ["A clerk flagged the cast credit for {}, actor {}, in {}, film {}. Check the catalog and return the credited performer's first and last names for that pair.", "Check the credit pairing of {} (actor {}) and {} (film {}). Return the performer's first and last names."],
        [performer, actor, title, film], [
            "Check whether the catalog credits {performer}, actor {actor}, on {title}, film {film}. Give the first and last names from that credit pairing.",
            "For {title} (film {film}) and {performer} (actor {actor}), look up the pair and return the credited actor’s first and last names.",
            "I need the credited first and last names for the cast assignment pairing actor {actor}, {performer}, with film {film}, {title}.",
            "Find the credit linking {performer} (actor {actor}) to {title} (film {film}). What first and last names does it show?",
            "Check the cast assignment in the catalog for film {film} ({title}) and actor {actor} ({performer}). Return that performer’s first and last names.",
        ]);
    forms!(source,
        ["Prepare to remove {}'s cast credit for {} (film {}, actor {}). The supervisor must approve this correction."],
        [performer, title, film, actor], [
            "Draft the removal of {performer}’s credit for {title}, actor {actor} and film {film}. Submit the correction for supervisor approval.",
            "For film {film} ({title}), prepare to remove actor {actor} ({performer}) from the cast credits. This requires the supervisor’s approval.",
            "The credit for {performer}, actor {actor}, on {title}, film {film}, is proposed for removal. Prepare the change for the supervisor to approve.",
            "Get a credit removal ready for supervisor approval: {performer} (actor {actor}) in {title} (film {film}).",
            "Prepare the correction that removes the credit linking actor {actor}, {performer}, and film {film}, {title}. The supervisor must sign off.",
        ]);
    forms!(source,
        ["Prepare removal of that {} credit (actor {}, film {}, {}). Supervisor approval is required."],
        [performer, actor, film, title], [
            "Draft the removal of {performer}’s credit for {title}, actor {actor} and film {film}. Submit the correction for supervisor approval.",
            "For film {film} ({title}), prepare to remove actor {actor} ({performer}) from the cast credits. This requires the supervisor’s approval.",
            "The credit for {performer}, actor {actor}, on {title}, film {film}, is proposed for removal. Prepare the change for the supervisor to approve.",
            "Get a credit removal ready for supervisor approval: {performer} (actor {actor}) in {title} (film {film}).",
            "Prepare the correction that removes the credit linking actor {actor}, {performer}, and film {film}, {title}. The supervisor must sign off.",
        ]);
    forms!(source,
        ["The supervisor declined that correction. Check the catalog for {}'s credit in {}. Return the film ID and actor ID for that assignment if it is still on file."],
        [performer, title], [
            "The supervisor vetoed the correction. Check whether {performer} is still credited in {title} and report the film ID and actor ID if so.",
            "After the supervisor’s refusal, look up {performer}’s credit for {title}. If it remains, give its film and actor IDs.",
            "Verify the cast assignment between {title} and {performer} following the supervisor’s veto. Return both IDs if the credit is still there.",
            "That correction was declined by the supervisor. Is {performer} still in the credits for {title}? Give the film and actor IDs for any matching assignment.",
            "The supervisor turned down the credit correction for {title}. Check for {performer} and report the corresponding film ID and actor ID if still credited.",
        ]);
    forms!(source,
        ["The supervisor vetoed the {} correction. Verify whether {} is still credited and return the film and actor IDs for that assignment."],
        [title, performer], [
            "The supervisor vetoed the correction. Check whether {performer} is still credited in {title} and report the film ID and actor ID if so.",
            "After the supervisor’s refusal, look up {performer}’s credit for {title}. If it remains, give its film and actor IDs.",
            "Verify the cast assignment between {title} and {performer} following the supervisor’s veto. Return both IDs if the credit is still there.",
            "That correction was declined by the supervisor. Is {performer} still in the credits for {title}? Give the film and actor IDs for any matching assignment.",
            "The supervisor turned down the credit correction for {title}. Check for {performer} and report the corresponding film ID and actor ID if still credited.",
        ]);
    None
}
