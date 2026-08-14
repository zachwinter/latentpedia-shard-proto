LOAD EXTENSION '/Users/zach/Dev/ladybug/extension/algo/build/libalgo.lbug_extension';
CALL TIMEOUT=86400000;
CALL PROJECT_GRAPH('G', ['wikidata_node'], ['wikidata_rel']);
COPY (CALL GDS_LEIDEN('G') RETURN node.rowid AS node_id, community_id AS cluster_id) TO '/Users/zach/Dev/latentpedia-shard-proto/data/leiden.parquet';
