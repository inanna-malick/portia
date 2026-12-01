pub(super) fn catalog(source: &str, ipc: bool) -> Option<Vec<String>> {
    forms!(source,
        ["Victor Stevens called about invoice 201. What issue date and total did we record for that bill?", "Look up invoice 201 for Victor Stevens. Return the issue date and posted total."],
        [], [
            "For Victor Stevens, find invoice 201 and tell me its issue date and posted total.",
            "What date and total are recorded on Victor Stevens’s invoice 201?",
            "I need the issue date alongside the posted total from invoice 201 for Victor Stevens.",
            "Pull up invoice 201 for Victor Stevens. When was it issued, and for what total?",
            "Copy the issue date and recorded total from Victor Stevens’s bill, invoice 201.",
        ], ipc, [
            "Retrieve issue date and posted total for Victor Stevens’s invoice 201.",
            "Resolve invoice 201 for Victor Stevens. Output the date issued and recorded total.",
            "Read the issue date and total posted on invoice 201 belonging to Victor Stevens.",
            "Report the date of issue alongside the posted total for invoice 201, Victor Stevens.",
            "Identify Victor Stevens’s invoice 201 and return its issue date and total.",
            "Report the issue date and invoice total recorded for Victor Stevens under invoice 201.",
        ]);
    forms!(source,
        ["He wants to check the charges. For invoice 201, how many units were billed and what do the line prices times their quantities add up to, to the nearest cent?", "Reconcile invoice 201 from its items. Return units billed and the sum of unit prices times quantities, rounded to cents."],
        [], [
            "For invoice 201, add up billed quantities and calculate the sum of each line’s unit price times its quantity, rounded to cents.",
            "What do the items on invoice 201 show for total units and extended prices? Sum price times quantity and round the amount to the nearest cent.",
            "Reconcile the items on invoice 201. I need billed units and the combined line amount from quantities times unit prices, to the nearest cent.",
            "Give me two figures for invoice 201: total units billed and item value summed at unit price times quantity, rounded to cents.",
            "Using the lines on invoice 201, report the quantity billed in total and the total of their prices times quantities to the nearest cent.",
        ], ipc, [
            "Aggregate the items on invoice 201. Return total quantity and the sum of price times quantity rounded to cents.",
            "Reconcile invoice 201 at item level. Sum billed units and extended line prices, rounding the amount to the nearest cent.",
            "Calculate billed quantity across invoice 201 items and sum unit price multiplied by quantity. Round the monetary total to cents.",
            "For invoice 201, total the quantities and their corresponding unit-price products. Deliver units and item amount to the nearest cent.",
            "Return two invoice 201 aggregates: units billed and summed line price times quantity, rounded to cents.",
            "For invoice 201, derive total units from billed quantities and item value from summed price-quantity products. Round value to cents.",
        ]);
    forms!(source,
        ["Close out the invoice 201 reconciliation with the posted total and the difference, posted minus itemized, rounded to cents.", "Deliver the reconciliation for invoice 201. Return the posted total and posted minus itemized, rounded to cents."],
        [], [
            "For invoice 201, return the posted total and subtract the itemized total from it. Round the difference to cents.",
            "What is the posted total on invoice 201, and how far above the itemized total does it fall? Give the signed difference to the nearest cent.",
            "I need the invoice 201 reconciliation showing its posted total alongside posted less itemized, rounded to cents.",
            "Take the itemized amount off the posted total for invoice 201. Report the posted total and that difference, rounded to the nearest cent.",
            "Close the books on invoice 201 by giving its posted total and its posted-minus-itemized difference in cents precision.",
        ], ipc, [
            "Report the posted total on invoice 201 and the posted total less its itemized total. Round the difference to cents.",
            "Reconcile invoice 201 by subtracting the itemized amount from the posted amount. Return the posted total and the difference rounded to cents.",
            "For invoice 201, compute posted minus itemized to the nearest cent. Include the posted total.",
            "Retrieve the posted total of invoice 201. Return it alongside the signed difference from the itemized total, rounded to cents.",
            "Complete the invoice 201 reconciliation with posted total and posted-minus-itemized variance to the nearest cent.",
            "Output the posted total of invoice 201 and its difference from the itemized total to the nearest cent, using posted less itemized.",
        ]);
    forms!(source,
        ["We're changing the desk card for CREATURES SHAKESPEARE. Which loans are still out? Give the loan and copy IDs in loan order.", "Audit outstanding loans of CREATURES SHAKESPEARE. Return loan ID and copy ID, ordered by loan ID."],
        [], [
            "Which copies of CREATURES SHAKESPEARE are still loaned out? List loan ID and copy ID in loan ID order.",
            "For CREATURES SHAKESPEARE, show each outstanding loan and its copy ID sorted by loan ID.",
            "I need the still-open loans on CREATURES SHAKESPEARE. Pair each loan ID with its copy ID, lowest loan ID first.",
            "Prepare the outstanding-loan list for CREATURES SHAKESPEARE with the loan and copy IDs, ordered by loan ID.",
            "Read off the open CREATURES SHAKESPEARE loans in loan ID order, giving both loan and copy IDs.",
        ], ipc, [
            "List outstanding CREATURES SHAKESPEARE loans by ascending loan ID. Include loan and copy IDs.",
            "For CREATURES SHAKESPEARE, return loan ID and copy ID for every open loan in loan ID order.",
            "Retrieve open loans of CREATURES SHAKESPEARE. Sort by loan ID and output that ID with the copy ID.",
            "Identify CREATURES SHAKESPEARE copies still on loan. Report loan and copy IDs ordered by loan ID.",
            "Audit still-open loans for CREATURES SHAKESPEARE in loan ID order, showing each loan ID and corresponding copy ID.",
            "Retrieve active loans of CREATURES SHAKESPEARE in ascending loan ID order and output loan ID paired with copy ID.",
        ]);
    forms!(source,
        ["Accounting needs the amount already collected on those still-open CREATURES SHAKESPEARE loans. Give the payment total to the nearest cent.", "Total the payments already collected on still-open CREATURES SHAKESPEARE loans. Round to cents."],
        [], [
            "How much has been collected on CREATURES SHAKESPEARE loans that remain open? Give the total rounded to cents.",
            "For outstanding CREATURES SHAKESPEARE loans, add up the payments received and round the sum to the nearest cent.",
            "I need the payment total for the still-open CREATURES SHAKESPEARE loans, to the nearest cent.",
            "Calculate receipts from loans of CREATURES SHAKESPEARE that are still out, rounded to cents.",
            "Look at the CREATURES SHAKESPEARE loans that have yet to close. What do their collected payments add up to, rounded to cents?",
        ], ipc, [
            "Sum collected payments on outstanding CREATURES SHAKESPEARE loans. Round to cents.",
            "For CREATURES SHAKESPEARE, restrict payments to loans still open. Return the total collected to the nearest cent.",
            "Calculate the amount already paid against still-open CREATURES SHAKESPEARE loans, rounded to cents.",
            "Aggregate payments received on CREATURES SHAKESPEARE loans that remain outstanding. Report the sum to the nearest cent.",
            "Return the collected payment total, rounded to cents, for outstanding loans of CREATURES SHAKESPEARE.",
            "Return the sum, rounded to cents, of payments collected on CREATURES SHAKESPEARE loans that are still outstanding.",
        ]);
    forms!(source,
        ["Set the replacement charge for CREATURES SHAKESPEARE to 19.99 only if every copy is back. If any are out, keep the existing price and identify the outstanding loans.", "Conditional price update for CREATURES SHAKESPEARE: set the replacement charge to 19.99 only when every copy is back. Otherwise hold and report the outstanding loans."],
        [], [
            "Check whether every copy of CREATURES SHAKESPEARE is back. If so, set its replacement charge to 19.99. If any are still out, keep the charge and list the outstanding loans.",
            "Only when all copies of CREATURES SHAKESPEARE have returned may the replacement charge become 19.99. Otherwise retain the existing charge and identify the open loans.",
            "For CREATURES SHAKESPEARE, set a 19.99 replacement charge if every copy is in. With any copy outstanding, leave the price alone and report the outstanding loans.",
            "I want the replacement charge for CREATURES SHAKESPEARE changed to 19.99 once all copies are back. If any are out, hold the price and name the outstanding loans.",
            "Keep the current replacement charge and identify outstanding loans if any copies of CREATURES SHAKESPEARE are out. If every copy is back, set the charge to 19.99.",
        ], ipc, [
            "Set the replacement charge for CREATURES SHAKESPEARE to 19.99 only if all copies are back. Otherwise retain the charge and report outstanding loans.",
            "Check all copies of CREATURES SHAKESPEARE for return. With all back, set replacement charge to 19.99. If any remain out, hold the charge and identify the open loans.",
            "For CREATURES SHAKESPEARE, preserve the existing price and list outstanding loans if any copy is out. Set replacement charge to 19.99 only when all are returned.",
            "Condition the CREATURES SHAKESPEARE replacement charge of 19.99 on every copy being back. Keep the existing amount and report outstanding loans otherwise.",
            "Verify return of every CREATURES SHAKESPEARE copy. Apply replacement charge 19.99 if complete; otherwise maintain the charge and identify open loans.",
            "Determine whether every CREATURES SHAKESPEARE copy is back. If so, update the replacement charge to 19.99. Otherwise identify outstanding loans and preserve the current charge.",
        ]);
    forms!(source,
        ["I'm preparing the artist card for {}. Which album titles are in this catalog? Return titles alphabetically.", "List the {} catalog albums, alphabetically by title."],
        [artist], [
            "List every catalog album by {artist} in alphabetical title order.",
            "Which albums does the catalog have for {artist}? Give me the titles alphabetically.",
            "For {artist}, prepare an alphabetized list of the catalog’s album titles.",
            "I need album titles for {artist}, sorted alphabetically from this catalog.",
            "Put the titles of all cataloged albums by {artist} in alphabetical order.",
        ], ipc, [
            "Return catalog album titles for {artist} in alphabetical order.",
            "Filter catalog albums by artist {artist}. Sort titles alphabetically.",
            "Enumerate all albums by {artist} in this catalog, ordering by title.",
            "Retrieve the album titles associated with {artist} and alphabetize the result.",
            "Produce an alphabetized title list of {artist} albums in the catalog.",
            "Report all album titles credited to {artist} in the catalog, sorted alphabetically.",
        ]);
    forms!(source,
        ["The producer chose {} from that card. Give me the first three track names in catalog ID order for the sleeve proof.", "Extract the first three track names for {} in catalog ID order."],
        [album], [
            "List the names of the first three tracks on {album} by catalog ID.",
            "For {album}, take the three tracks with the lowest catalog IDs and give their names in ID order.",
            "Which three track names come first for {album} when sorted by catalog ID?",
            "I need a list in catalog ID order of the first three track names from {album}.",
            "Sort the tracks on {album} by catalog ID and tell me the first three names.",
        ], ipc, [
            "Return the first three track names on {album} by ascending catalog ID.",
            "Order tracks on {album} by catalog ID. Extract the first three names.",
            "Select the three lowest catalog IDs on {album} and list the corresponding track names in order.",
            "Retrieve three tracks from the start of the catalog-ID sequence for {album}. Output names in that sequence.",
            "Enumerate the first three names for {album} under ascending track catalog ID.",
            "Read three track names for {album} starting at its lowest catalog ID and proceeding in ID order.",
        ]);
    forms!(source,
        ["For the final callout on {}, which track runs longest? Give its name and duration in milliseconds. Break a tie with the lowest track ID.", "Retrieve the longest track on {}. Return its name and milliseconds, resolving a tie by lowest track ID."],
        [album], [
            "Which track on {album} has the longest duration in milliseconds? Give its name and duration, using the lowest track ID to break ties.",
            "Find the longest recording on {album}. I need its name and milliseconds. If tied, take the lowest track ID.",
            "For {album}, return the track name and duration in milliseconds at the top of a longest-first ranking, with lowest track ID first in a tie.",
            "Choose the longest track from {album}, favoring the lowest track ID when durations match. What are its name and running time in milliseconds?",
            "I need the name and milliseconds for the maximum-duration track on {album}. Resolve any tie in favor of the lowest track ID.",
        ], ipc, [
            "Find the longest track on {album} by milliseconds, breaking ties with lowest track ID. Return name and milliseconds.",
            "Rank tracks on {album} by decreasing duration and increasing track ID. Report the leading track’s name and milliseconds.",
            "Return the name and duration in milliseconds of the longest track on {album}; choose the smallest track ID at a tie.",
            "Resolve the maximum track duration on {album} to a single track using the lowest tied ID. Output its name and milliseconds.",
            "Locate the longest track for {album}. Return the track name and running milliseconds, with lowest track ID taking precedence on equal duration.",
            "Report the name and milliseconds of the longest track on {album}. In a duration tie, use the lowest track ID.",
        ]);
    forms!(source,
        ["We need a timing sheet for {}. How many recordings does this album contain, and what is their combined duration in milliseconds?", "Calculate recording count and total milliseconds for {}."],
        [album], [
            "For {album}, return the recording count and the sum of their durations in milliseconds.",
            "How many recordings are on {album}, and how many milliseconds do they run altogether?",
            "Add up the recordings on {album}. I need both their count and their combined running time in milliseconds.",
            "Give me the number of recordings and total playing time in milliseconds for {album}.",
            "Prepare a timing total for {album} showing recording count and aggregate milliseconds.",
        ], ipc, [
            "Count recordings on {album} and sum their durations in milliseconds.",
            "Return recording count and aggregate runtime in milliseconds for {album}.",
            "Aggregate {album} recordings into a count and a total duration in milliseconds.",
            "Calculate the combined milliseconds of recordings on {album}. Include their count.",
            "Report two album totals for {album}: number of recordings and summed duration in milliseconds.",
            "Determine the number of recordings on {album} along with the sum of their running times in milliseconds.",
        ]);
    forms!(source,
        ["On that same {} sheet, list the three longest recordings with their duration in milliseconds, longest first. Break ties by track ID.", "Rank the three longest recordings on {}. Return name and milliseconds, descending by duration then ascending by track ID."],
        [album], [
            "For {album}, list the three longest recordings by name and milliseconds, descending by duration and then ascending by track ID.",
            "Which three recordings on {album} run longest? Give names and durations in milliseconds, longest first with lower track IDs first in ties.",
            "Rank recordings on {album} by decreasing duration and increasing track ID for ties. Report the top three names and milliseconds.",
            "I need three names with running times in milliseconds from {album}: its longest recordings in descending duration order, ties by lowest track ID.",
            "Take the three longest recordings from {album}. Give each name and milliseconds, starting with the longest and using ascending track ID for ties.",
        ], ipc, [
            "Rank {album} recordings by descending duration, then ascending track ID. Return names and milliseconds for the first three.",
            "Retrieve the three longest recordings on {album}. Output names and durations in milliseconds, longest first and lower track ID first on ties.",
            "For {album}, order recordings longest to shortest, breaking ties by ascending track ID. List the top three names and milliseconds.",
            "Extract three recording names and durations in milliseconds from {album}, ordered by decreasing length and increasing track ID.",
            "Report the three longest {album} recordings by name and milliseconds in descending length order, with tied rows sorted by track ID.",
            "For {album}, report names and milliseconds of the first three tracks when ordered by descending length and then ascending track ID.",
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
        ], ipc, [
            "Count tracks on {album} whose duration exceeds {limit} milliseconds.",
            "Filter {album} recordings to durations strictly above {limit} milliseconds. Return the count.",
            "Report how many recordings on {album} run longer than {limit} milliseconds.",
            "Compute the track count for {album} using an exclusive lower bound of {limit} milliseconds.",
            "Return the number of {album} recordings exceeding {limit} milliseconds of runtime.",
            "Calculate how many tracks on {album} have durations greater than {limit} milliseconds.",
        ]);
    forms!(source,
        ["A sleeve correction came in for recording {}. Show me the catalog ID and current display title before we touch it.", "Inspect recording {}. Return its catalog ID and existing display title."],
        [id], [
            "Before any change, return the catalog ID and current display title of recording {id}.",
            "What ID and display title are currently on file for recording {id}?",
            "For recording {id}, check its existing display title and report it with the catalog ID.",
            "Look up recording {id} and give its catalog ID alongside the title currently displayed.",
            "I need the present catalog details for recording {id}: its ID and display title.",
        ], ipc, [
            "Read the current catalog ID and display title of recording {id}.",
            "Retrieve recording {id} before correction. Return its ID and existing display title.",
            "Inspect the stored display title for recording {id}. Include its catalog ID.",
            "Report the catalog ID and title currently displayed for recording {id}.",
            "Resolve recording {id} to its ID and current display title.",
            "Report both the catalog ID and the present display title on recording {id} before editing.",
        ]);
    forms!(source,
        ["I approve the proposed review label for recording {}. Change only its display title to '{}' and verify the saved title.", "Approved correction: update only recording {}'s display title to '{}'. Verify the stored value."],
        [id, title], [
            "The correction is approved. Set only the display title on recording {id} to '{title}', then check the saved title.",
            "For recording {id}, I approve changing just its display title to '{title}'. Verify the title after saving.",
            "Apply the approved title correction to recording {id}. Change only the display title to '{title}' and confirm the stored value.",
            "Use '{title}' as the display title of recording {id}. I approve that change alone. Check the saved title afterward.",
            "I authorize a display-title-only edit for recording {id}: set it to '{title}' and verify what was stored.",
        ], ipc, [
            "Apply the approved display-title edit to recording {id}. Set only that title to '{title}' and verify the saved value.",
            "Update only the display title of recording {id} to '{title}' under the stated approval. Check the stored title.",
            "For recording {id}, execute the approved rename to '{title}' on the display title alone. Verify after writing.",
            "The approved correction covers only recording {id}’s display title. Assign '{title}' and confirm the saved title.",
            "Change the display title on recording {id} to '{title}' as approved, modifying nothing else. Validate the stored result.",
            "Under the approved correction, assign '{title}' only to the display-title field of recording {id}. Re-read the saved title.",
        ]);
    forms!(source,
        ["Before I close the correction, show the saved IDs and titles for recordings {} and {} in ID order so I can compare the adjacent entry.", "Compare catalog IDs {} and {} after the update. Return IDs and saved titles in ID order."],
        [id, next], [
            "Compare recordings {id} and {next} after the change. List their IDs and stored titles in ID order.",
            "For recordings {id} and {next}, what IDs and titles are now saved? Put the lower ID first.",
            "Show me the saved title and ID for each of recordings {id} and {next}, sorted by ID.",
            "Please check the adjacent entries {id} and {next} after the edit and return their IDs and titles in ID order.",
            "I need the post-edit comparison for recordings {id} and {next}: IDs and stored titles, ascending by ID.",
        ], ipc, [
            "Return current IDs and saved titles for recordings {id} and {next}, ordered by ID.",
            "Compare recordings {id} and {next} after the edit. Report IDs and stored titles in ascending ID order.",
            "Retrieve saved title and catalog ID for each of {id} and {next}. Sort by catalog ID.",
            "For recordings {id} and {next}, list their post-update IDs and titles, lowest ID first.",
            "Read the adjacent recording entries {id} and {next} and output IDs and saved titles in ID order.",
            "Look up recordings {id} and {next} after the correction and output both IDs and titles ordered by recording ID.",
        ]);
    forms!(source,
        ["I'm assembling the {} shelf in this catalog. Which film titles belong on it? List the titles alphabetically.", "List all {} shelf titles alphabetically."],
        [category], [
            "Which film titles are on the {category} shelf? List them alphabetically.",
            "Give me an alphabetized title list for the {category} shelf in this catalog.",
            "For the {category} category, return all film titles in alphabetical order.",
            "I need all titles assigned to the {category} shelf, sorted alphabetically.",
            "Put the catalog’s {category} film titles in alphabetical order for the shelf list.",
        ], ipc, [
            "Enumerate every {category} shelf title in alphabetical order.",
            "Retrieve all film titles on the {category} shelf, sorting alphabetically.",
            "Order the catalog’s {category} film titles alphabetically and return the list.",
            "Filter catalog films to the {category} shelf. Output alphabetized titles.",
            "Produce the complete alphabetical title list for the {category} shelf.",
            "Retrieve titles of all films categorized on the {category} shelf. Order the result alphabetically.",
        ]);
    forms!(source,
        ["Pull {} from that shelf for the display. Which three credited performers have the lowest actor IDs? Give first and last names in ID order.", "For {}, return the first and last names of the three credited performers with the lowest actor IDs. Keep ID order."],
        [title], [
            "For {title}, list first and last names of the three credited performers with the lowest actor IDs, starting with the lowest ID.",
            "Which three credited performers on {title} come first by actor ID? Give first and last names in that order.",
            "Sort the cast credits on {title} by actor ID. Return the first three performers’ first and last names.",
            "I need three cast credits for {title}: the lowest actor IDs in ascending order, with each performer’s first and last names.",
            "Take the three smallest actor IDs credited in {title} and give their performers’ first and last names in ID order.",
        ], ipc, [
            "Return first and last names of the three credited performers on {title} with lowest actor IDs, sorted ascending by ID.",
            "Sort {title} cast credits by actor ID. Extract the first three performers’ first and last names.",
            "Retrieve the three lowest actor IDs credited on {title}. Output first and last names in ID order.",
            "For {title}, rank credited performers by ascending actor ID and list the first three first/last name pairs.",
            "Select the three smallest actor IDs among {title} credits and report performer first and last names lowest ID first.",
            "Identify the first three {title} cast credits in increasing actor ID order. Report each first and last name in that order.",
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
        ],
        ipc,
        [
            "Count all performers credited in {title}.",
            "Return the total credited cast count for {title}.",
            "Calculate the number of performers on the {title} credit list.",
            "For {title}, aggregate all credited performers into a total count.",
            "Report the full count of credited performers for the film {title}.",
            "Determine the total number of performers with a credit for {title}.",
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
        ], ipc, [
            "Retrieve the title, runtime in minutes and checkout term in days for {title}.",
            "Return the catalog title of {title} with its playback length in minutes and checkout duration in days.",
            "Extract desk-card values for {title}: title, running time in minutes and permitted checkout days.",
            "Read the film record for {title}. Report title, runtime minutes and rental period days.",
            "Provide the title and both desk-card durations for {title}, running time in minutes and checkout period in days.",
            "Read the title and running minutes for {title} alongside the rental period in days.",
        ]);
    forms!(source,
        ["A caller at the desk asks how long {} is. Check which duration the caller needs, then give that one number.", "Resolve which duration the requester needs for {}, then return that duration."],
        [title], [
            "Someone wants to know how long {title} is. Clarify which duration they mean, then report that figure.",
            "For {title}, establish which duration the requester is asking about before giving a single number.",
            "Which duration does the caller want for {title}? Check with them, then give the requested duration.",
            "I have a question about the duration of {title}. Find out which duration I need, then return just that figure.",
            "The desk request asks how long {title} is. Confirm the intended duration before reporting the number.",
        ], ipc, [
            "Clarify the requested duration for {title}. Return only the selected duration.",
            "Resolve the requester’s meaning of duration for {title} before reporting one number.",
            "For {title}, confirm which duration is needed and then report that duration.",
            "Determine the requested duration measure for {title} with the requester. Provide the corresponding figure.",
            "Obtain clarification on which duration of {title} the requester means, then output that duration.",
            "Confirm the meaning of the duration request for {title} with its requester. Return the one requested figure.",
        ]);
    forms!(source,
        ["Now find up to three other {} films with at least {} minutes of running time. Exclude {}, list title and minutes, shortest first, then by film ID.", "Find at most three other {} films running at least {} minutes. Exclude {}. Return titles and minutes ordered by length then film ID."],
        [rating, minutes, title], [
            "Exclude {title} and find up to three other {rating} titles that run at least {minutes} minutes. Return title and minutes in increasing runtime order, then by film ID.",
            "Of the {rating} films other than {title} with runtimes of {minutes} minutes or more, give up to three titles and minutes, shortest first with film ID breaking ties.",
            "I need at most three alternatives to {title}, all rated {rating} and at least {minutes} minutes long. List title and runtime in minutes, ascending by runtime then film ID.",
            "Filter {rating} films to at least {minutes} minutes, leaving out {title}. Sort by increasing length and film ID and return the first three, or fewer, with titles and minutes.",
            "Which other {rating} titles run {minutes} minutes or longer? Exclude {title} and give at most three with minutes, increasing by length and then film ID.",
        ], ipc, [
            "Find at most three {rating} films other than {title} with runtime at least {minutes} minutes. Return titles and minutes sorted by runtime then film ID.",
            "Filter to {rating} films running {minutes} minutes or longer, excluding {title}. Return up to three titles and runtimes in ascending order of length and film ID.",
            "For {rating} films, exclude {title} and enforce a minimum runtime of {minutes} minutes. Output at most three titles and minutes, shortest first with film ID breaking ties.",
            "Retrieve up to three alternatives to {title} rated {rating} and running at least {minutes} minutes. Report title and minutes by ascending runtime then film ID.",
            "Order {rating} films other than {title} by runtime then film ID, considering only films of {minutes} minutes or more. Return the first three or fewer with titles and minutes.",
            "Report at most three {rating} films of {minutes} minutes or longer other than {title}. Output titles and minutes in order of increasing length then film ID.",
        ]);
    forms!(source,
        ["A clerk flagged the cast credit for {}, actor {}, in {}, film {}. Check the catalog and return the credited performer's first and last names for that pair.", "Check the credit pairing of {} (actor {}) and {} (film {}). Return the performer's first and last names."],
        [performer, actor, title, film], [
            "Check whether the catalog credits {performer}, actor {actor}, on {title}, film {film}. Give the first and last names from that credit pairing.",
            "For {title} (film {film}) and {performer} (actor {actor}), look up the pair and return the credited actor’s first and last names.",
            "I need the credited first and last names for the cast assignment pairing actor {actor}, {performer}, with film {film}, {title}.",
            "Find the credit linking {performer} (actor {actor}) to {title} (film {film}). What first and last names does it show?",
            "Check the cast assignment in the catalog for film {film} ({title}) and actor {actor} ({performer}). Return that performer’s first and last names.",
        ], ipc, [
            "Verify the credit for {performer} (actor {actor}) on {title} (film {film}). Return the credited first and last names.",
            "Resolve the cast assignment pairing actor {actor}, {performer}, with film {film}, {title}. Output the performer’s first and last names.",
            "Retrieve first and last names from the cast credit for {title} (film {film}) and {performer} (actor {actor}).",
            "Check the performer credited on the {performer}/{title} assignment using actor {actor} and film {film}. Report first and last names.",
            "Inspect the credit linking actor {actor} ({performer}) to film {film} ({title}). Give the credited performer’s first and last names.",
            "Locate the catalog credit for {performer}, actor {actor}, paired with {title}, film {film}. Return the credited first and last names.",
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
        ], ipc, [
            "Prepare removal of {performer}’s credit for {title}, actor {actor} and film {film}. Require supervisor approval.",
            "Stage the deletion of the credit pairing actor {actor} ({performer}) with film {film} ({title}) for the supervisor’s approval.",
            "Submit the proposed removal of {performer} from the credits for {title}, actor {actor} and film {film}, to the supervisor for approval.",
            "Draft a cast-credit removal for film {film}, {title}, and actor {actor}, {performer}. Obtain supervisor approval for the change.",
            "Prepare the correction removing the named {performer} credit from {title} (film {film}, actor {actor}), subject to supervisor approval.",
            "Draft removal of the cast assignment between {performer}, actor {actor}, and {title}, film {film}. Supervisor approval is required.",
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
        ], ipc, [
            "Following the supervisor’s veto, check {performer}’s {title} credit. Return the film and actor IDs if the assignment remains.",
            "Verify whether {title} still credits {performer} after the supervisor declined the correction. Report the matching film and actor IDs.",
            "Audit the vetoed {title} credit change for {performer}. If the credit is still on file, output the film ID and actor ID.",
            "Check the assignment between {title} and {performer} following supervisor rejection. List the film ID and actor ID for any retained credit.",
            "After the supervisor vetoed the correction, inspect the catalog for {performer} on {title}. Return its film and actor IDs if still credited.",
            "Verify the credit linking {performer} and {title} after the supervisor refused the correction. Return film and actor IDs if the assignment remains.",
        ]);
    None
}
