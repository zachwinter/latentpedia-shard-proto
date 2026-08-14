CALL TIMEOUT=86400000;
COPY (MATCH (a:wikidata_node)-[r:wikidata_rel]->(b:wikidata_node) RETURN a.rowid AS src, b.rowid AS dst) TO '/Users/zach/Dev/latentpedia-shard-proto/data/edges_directed.parquet';
