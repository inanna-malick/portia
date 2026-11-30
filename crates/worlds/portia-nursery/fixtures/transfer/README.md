# External SQL transfer sources

These two upstream SQLite catalogs supply the held-out transfer bank. The 12 commissions share two independent physical databases. Six three-room conversations run per database. The bank retains its fixed English commissions, real names, row values, keys and foreign-key relationships across campaign seeds. Both channels can run the same commissions.

* Chinook uses the database from Luis Rocha's v1.4.5 release, under the MIT license. The slice contains the first twelve artist IDs, their albums and tracks, and the original genre and media-type dictionaries. [Pinned SQLite source](https://github.com/lerocha/chinook-database/blob/4a944a942426e1f3263fe539155fb7ef92b04b4a/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite)
* Sakila uses jOOQ's SQLite distribution of the DB Software Laboratory port of the MySQL sample database. The slice contains the first 48 film IDs, their cast and category links, participating actors, and the language and category dictionaries. The directory carries the repository license, port attribution and original MySQL AB notice. [Pinned SQLite source](https://github.com/jOOQ/sakila/tree/e089a5b1ec9af0df7a9c6a5d47d49fa1736a4e84/sqlite-sakila-db)

Each manifest records the exact upstream commit, input URLs and SHA-256 checksums, per-table row counts, and checksums of both bundled SQL files. Generate the same files with `nix-shell --run 'python3 crates/worlds/portia-nursery/fixtures/transfer/reproduce.py'`. For offline reproduction pass `--cache DIRECTORY` containing the pinned inputs named `chinook.db`, `sakila-schema` and `sakila-rows`. Running the bank always uses the bundled files.

The loader inserts Sakila's original historical values before installing the original triggers. Installing them during the historical load would replace upstream timestamps with the installation clock. The resulting database retains the triggers for subsequent session actions.

For the Chinook broadcast-clock requests, the grader runs both the submitted SQL and the reference on each of three disposable snapshots. One album track takes durations of 239999, 240000 and 240001 milliseconds. This checks the requested strict cutoff even when every duration in the published album falls away from the boundary.
