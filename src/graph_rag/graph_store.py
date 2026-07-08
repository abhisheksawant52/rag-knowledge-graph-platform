"""Neo4j-backed knowledge graph storage."""

from __future__ import annotations

from typing import Any

from graph_rag.config import Settings
from graph_rag.extraction import Entity, Relation
from graph_rag.logging_config import get_logger

logger = get_logger(__name__)


class Neo4jGraphStore:
    """Wraps the Neo4j driver to upsert entities/relations and run traversals.

    The driver is constructed lazily on first use so that importing this
    module or instantiating this class never opens a network connection.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._driver = None

    @property
    def driver(self):
        """Lazily construct and cache the Neo4j driver."""
        if self._driver is None:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(
                self._settings.neo4j_uri,
                auth=(self._settings.neo4j_user, self._settings.neo4j_password),
            )
        return self._driver

    def close(self) -> None:
        """Close the underlying driver connection, if one was opened."""
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def upsert_entity(self, entity: Entity) -> None:
        """Create or update a single entity node in the graph."""
        query = (
            "MERGE (e:Entity {name: $name}) "
            "SET e.type = $type, e.description = $description"
        )
        self._run(
            query,
            name=entity.name,
            type=entity.type,
            description=entity.description,
        )

    def upsert_relation(self, relation: Relation) -> None:
        """Create or update a relationship edge between two entity nodes."""
        query = (
            "MERGE (s:Entity {name: $source}) "
            "MERGE (t:Entity {name: $target}) "
            "MERGE (s)-[r:RELATES_TO {type: $relation_type}]->(t) "
            "SET r.description = $description"
        )
        self._run(
            query,
            source=relation.source,
            target=relation.target,
            relation_type=relation.relation_type,
            description=relation.description,
        )

    def traverse(self, start_entity: str, max_hops: int) -> list[dict[str, Any]]:
        """Traverse outward from a starting entity up to ``max_hops`` hops.

        Returns a list of plain dicts describing reachable entities and the
        path used to reach them. If Neo4j is not reachable (e.g. not
        configured in this environment), an empty list is returned rather
        than raising, so callers degrade gracefully.
        """
        query = (
            f"MATCH path = (s:Entity {{name: $start}})-[*1..{max_hops}]-(e:Entity) "
            "RETURN DISTINCT e.name AS name, e.type AS type, length(path) AS hops "
            "ORDER BY hops"
        )
        try:
            records = self._run(query, start=start_entity)
        except Exception:
            logger.exception("Graph traversal failed; returning no results")
            return []
        return [dict(record) for record in records]

    def _run(self, query: str, **parameters: Any) -> list[dict[str, Any]]:
        """Execute a Cypher query and return the resulting records as dicts."""
        with self.driver.session(database=self._settings.neo4j_database) as session:
            result = session.run(query, **parameters)
            return [dict(record) for record in result]
