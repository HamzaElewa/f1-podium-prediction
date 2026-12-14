# Milestone 2 knowledge-graph builder, copied unchanged except for two I/O lines:
# CONFIG_PATH and DATA_DIR are read from the environment (defaults: ../config.txt and ../data).
# Labels, properties, relationship types and directions are exactly the Milestone 2 schema.

import os
import csv
import certifi
from datetime import date
from neo4j import GraphDatabase

# --------------------------------------------------
# 1. CONNECTION AND CONFIGURATION
# --------------------------------------------------

os.environ["SSL_CERT_FILE"] = certifi.where()

config = {}

CONFIG_PATH = os.environ.get("F1_CONFIG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config.txt"))
DATA_DIR = os.environ.get("F1_DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()
        if line and "=" in line:
            key, value = line.split("=", 1)
            config[key.strip()] = value.strip()

URI = config["URI"]
USERNAME = config["USERNAME"]
PASSWORD = config["PASSWORD"]
DATABASE = config["DATABASE"]


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def read_csv(filename):
    """Read a CSV file and return its rows as dictionaries."""
    with open(os.path.join(DATA_DIR, filename), "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def is_missing(value):
    """Check for missing Ergast CSV values."""
    return value is None or value.strip() in ("", r"\N")


def convert(value, data_type):
    """Convert CSV values into the correct Python data types."""
    if is_missing(value):
        return None

    value = value.strip()

    if data_type == "int":
        return int(float(value))

    if data_type == "float":
        return float(value)

    if data_type == "date":
        return date.fromisoformat(value)

    return value


def make_properties(row, schema):
    """
    Build a node property dictionary.
    Missing values are excluded completely.
    """
    properties = {}

    for property_name, (column_name, data_type) in schema.items():
        value = convert(row.get(column_name), data_type)

        if value is not None:
            properties[property_name] = value

    return properties


def batches(items, batch_size=1000):
    """Split a list into smaller batches."""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]


# --------------------------------------------------
# 3. CREATE UNIQUENESS CONSTRAINTS
# --------------------------------------------------

def create_constraints(session):
    constraints = [
        "CREATE CONSTRAINT driver_id IF NOT EXISTS "
        "FOR (n:Driver) REQUIRE n.driverId IS UNIQUE",

        "CREATE CONSTRAINT constructor_id IF NOT EXISTS "
        "FOR (n:Constructor) REQUIRE n.constructorId IS UNIQUE",

        "CREATE CONSTRAINT circuit_id IF NOT EXISTS "
        "FOR (n:Circuit) REQUIRE n.circuitId IS UNIQUE",

        "CREATE CONSTRAINT season_year IF NOT EXISTS "
        "FOR (n:Season) REQUIRE n.year IS UNIQUE",

        "CREATE CONSTRAINT status_id IF NOT EXISTS "
        "FOR (n:Status) REQUIRE n.statusId IS UNIQUE",

        "CREATE CONSTRAINT race_id IF NOT EXISTS "
        "FOR (n:Race) REQUIRE n.raceId IS UNIQUE",

        "CREATE CONSTRAINT result_id IF NOT EXISTS "
        "FOR (n:Result) REQUIRE n.resultId IS UNIQUE",

        "CREATE CONSTRAINT qualifying_id IF NOT EXISTS "
        "FOR (n:Qualifying) REQUIRE n.qualifyId IS UNIQUE",

        "CREATE CONSTRAINT pitstop_id IF NOT EXISTS "
        "FOR (n:PitStop) REQUIRE n.eventId IS UNIQUE"
    ]

    for query in constraints:
        session.run(query)


# --------------------------------------------------
# 4. CREATE NODES
# --------------------------------------------------

def create_nodes(session, label, key_property, rows):
    """Create or update nodes without creating duplicates."""

    query = f"""
    UNWIND $rows AS row
    MERGE (n:{label} {{{key_property}: row.key}})
    SET n += row.properties
    """

    for batch in batches(rows):
        session.run(query, rows=batch)

    print(f"{label}: processed {len(rows)} nodes")


# --------------------------------------------------
# 5. CREATE RELATIONSHIPS
# --------------------------------------------------

def create_relationships(
    session,
    from_label,
    from_key,
    to_label,
    to_key,
    relationship,
    rows
):
    """Create relationships without duplicates."""

    query = f"""
    UNWIND $rows AS row
    MATCH (a:{from_label} {{{from_key}: row.from_id}})
    MATCH (b:{to_label} {{{to_key}: row.to_id}})
    MERGE (a)-[:{relationship}]->(b)
    """

    for batch in batches(rows):
        session.run(query, rows=batch)

    print(f"{relationship}: processed {len(rows)} relationships")


def relationship_rows(rows, from_column, to_column):
    """Prepare relationship data from CSV columns."""

    result = []

    for row in rows:
        from_id = convert(row.get(from_column), "int")
        to_id = convert(row.get(to_column), "int")

        if from_id is not None and to_id is not None:
            result.append({
                "from_id": from_id,
                "to_id": to_id
            })

    return result


# --------------------------------------------------
# 6. MAIN IMPORT FUNCTION
# --------------------------------------------------

def import_knowledge_graph(session):

    # Read all nine CSV files
    drivers = read_csv("drivers.csv")
    constructors = read_csv("constructors.csv")
    circuits = read_csv("circuits.csv")
    seasons = read_csv("seasons.csv")
    status = read_csv("status.csv")
    races = read_csv("races.csv")
    results = read_csv("results.csv")
    qualifying = read_csv("qualifying.csv")
    pit_stops = read_csv("pit_stops.csv")

    print("\nAll CSV files loaded successfully!")

    # ----------------------------------------------
    # A. ENTITY NODES
    # ----------------------------------------------

    driver_schema = {
        "driverId": ("driverId", "int"),
        "driverRef": ("driverRef", "str"),
        "number": ("number", "str"),
        "code": ("code", "str"),
        "forename": ("forename", "str"),
        "surname": ("surname", "str"),
        "dob": ("dob", "date"),
        "nationality": ("nationality", "str")
    }

    constructor_schema = {
        "constructorId": ("constructorId", "int"),
        "constructorRef": ("constructorRef", "str"),
        "constructor_name": ("name", "str"),
        "constructor_nationality": ("nationality", "str")
    }

    circuit_schema = {
        "circuitId": ("circuitId", "int"),
        "circuitRef": ("circuitRef", "str"),
        "circuit_name": ("name", "str"),
        "circuit_loc": ("location", "str"),
        "circuit_country": ("country", "str"),
        "lat": ("lat", "float"),
        "lng": ("lng", "float"),
        "alt": ("alt", "int")
    }

    season_schema = {
        "year": ("year", "int")
    }

    status_schema = {
        "statusId": ("statusId", "int"),
        "status": ("status", "str")
    }

    race_schema = {
        "raceId": ("raceId", "int"),
        "year": ("year", "int"),
        "round": ("round", "int"),
        "name": ("name", "str"),
        "date": ("date", "date"),
        "time": ("time", "str")
    }

    create_nodes(
        session, "Driver", "driverId",
        [
            {
                "key": props["driverId"],
                "properties": props
            }
            for row in drivers
            if (props := make_properties(row, driver_schema))
        ]
    )

    create_nodes(
        session, "Constructor", "constructorId",
        [
            {
                "key": props["constructorId"],
                "properties": props
            }
            for row in constructors
            if (props := make_properties(row, constructor_schema))
        ]
    )

    create_nodes(
        session, "Circuit", "circuitId",
        [
            {
                "key": props["circuitId"],
                "properties": props
            }
            for row in circuits
            if (props := make_properties(row, circuit_schema))
        ]
    )

    create_nodes(
        session, "Season", "year",
        [
            {
                "key": props["year"],
                "properties": props
            }
            for row in seasons
            if (props := make_properties(row, season_schema))
        ]
    )

    create_nodes(
        session, "Status", "statusId",
        [
            {
                "key": props["statusId"],
                "properties": props
            }
            for row in status
            if (props := make_properties(row, status_schema))
        ]
    )

    create_nodes(
        session, "Race", "raceId",
        [
            {
                "key": props["raceId"],
                "properties": props
            }
            for row in races
            if (props := make_properties(row, race_schema))
        ]
    )

    # ----------------------------------------------
    # B. FACT NODES
    # ----------------------------------------------

    result_schema = {
        "resultId": ("resultId", "int"),
        "number": ("number", "int"),
        "grid": ("grid", "int"),
        "position": ("position", "int"),
        "positionText": ("positionText", "str"),
        "positionOrder": ("positionOrder", "int"),
        "points": ("points", "float"),
        "laps": ("laps", "int"),
        "time": ("time", "str"),
        "milliseconds": ("milliseconds", "int"),
        "fastestLap": ("fastestLap", "int"),
        "rank": ("rank", "int"),
        "fastestLapTime": ("fastestLapTime", "str"),
        "fastestLapSpeed": ("fastestLapSpeed", "float")
    }

    qualifying_schema = {
        "qualifyId": ("qualifyId", "int"),
        "number": ("number", "int"),
        "position": ("position", "int"),
        "q1": ("q1", "str"),
        "q2": ("q2", "str"),
        "q3": ("q3", "str")
    }

    result_nodes = []

    for row in results:
        props = make_properties(row, result_schema)

        if "resultId" in props:
            result_nodes.append({
                "key": props["resultId"],
                "properties": props
            })

    create_nodes(
        session, "Result", "resultId", result_nodes
    )

    qualifying_nodes = []

    for row in qualifying:
        props = make_properties(row, qualifying_schema)

        if "qualifyId" in props:
            qualifying_nodes.append({
                "key": props["qualifyId"],
                "properties": props
            })

    create_nodes(
        session, "Qualifying", "qualifyId", qualifying_nodes
    )

    pit_stop_nodes = []

    for row in pit_stops:
        race_id = convert(row.get("raceId"), "int")
        driver_id = convert(row.get("driverId"), "int")
        stop = convert(row.get("stop"), "int")

        if race_id is None or driver_id is None or stop is None:
            continue

        event_id = f"{race_id}:{driver_id}:{stop}"

        props = {
            "eventId": event_id,
            "raceId": race_id,
            "driverId": driver_id,
            "stop": stop
        }

        for property_name, column_name, data_type in [
            ("lap", "lap", "int"),
            ("time", "time", "str"),
            ("duration", "duration", "str"),
            ("milliseconds", "milliseconds", "int")
        ]:
            value = convert(row.get(column_name), data_type)

            if value is not None:
                props[property_name] = value

        pit_stop_nodes.append({
            "key": event_id,
            "properties": props
        })

    create_nodes(
        session, "PitStop", "eventId", pit_stop_nodes
    )

    # ----------------------------------------------
    # C. RACE RELATIONSHIPS
    # ----------------------------------------------

    create_relationships(
        session, "Race", "raceId",
        "Circuit", "circuitId",
        "AT_CIRCUIT",
        relationship_rows(races, "raceId", "circuitId")
    )

    create_relationships(
        session, "Race", "raceId",
        "Season", "year",
        "IN_SEASON",
        relationship_rows(races, "raceId", "year")
    )

    # ----------------------------------------------
    # D. RESULT RELATIONSHIPS
    # ----------------------------------------------

    create_relationships(
        session, "Result", "resultId",
        "Race", "raceId",
        "FOR_RACE",
        relationship_rows(results, "resultId", "raceId")
    )

    create_relationships(
        session, "Result", "resultId",
        "Driver", "driverId",
        "BY_DRIVER",
        relationship_rows(results, "resultId", "driverId")
    )

    create_relationships(
        session, "Result", "resultId",
        "Constructor", "constructorId",
        "FOR_CONSTRUCTOR",
        relationship_rows(results, "resultId", "constructorId")
    )

    create_relationships(
        session, "Result", "resultId",
        "Status", "statusId",
        "HAS_STATUS",
        relationship_rows(results, "resultId", "statusId")
    )

    # ----------------------------------------------
    # E. QUALIFYING RELATIONSHIPS
    # ----------------------------------------------

    create_relationships(
        session, "Qualifying", "qualifyId",
        "Race", "raceId",
        "FOR_RACE",
        relationship_rows(qualifying, "qualifyId", "raceId")
    )

    create_relationships(
        session, "Qualifying", "qualifyId",
        "Driver", "driverId",
        "BY_DRIVER",
        relationship_rows(qualifying, "qualifyId", "driverId")
    )

    create_relationships(
        session, "Qualifying", "qualifyId",
        "Constructor", "constructorId",
        "FOR_CONSTRUCTOR",
        relationship_rows(qualifying, "qualifyId", "constructorId")
    )

    # ----------------------------------------------
    # F. PIT STOP RELATIONSHIPS
    # ----------------------------------------------

    pit_stop_race_relationships = []
    pit_stop_driver_relationships = []

    for row in pit_stops:
        race_id = convert(row.get("raceId"), "int")
        driver_id = convert(row.get("driverId"), "int")
        stop = convert(row.get("stop"), "int")

        if race_id is None or driver_id is None or stop is None:
            continue

        event_id = f"{race_id}:{driver_id}:{stop}"

        pit_stop_race_relationships.append({
            "from_id": event_id,
            "to_id": race_id
        })

        pit_stop_driver_relationships.append({
            "from_id": event_id,
            "to_id": driver_id
        })

    create_relationships(
        session, "PitStop", "eventId",
        "Race", "raceId",
        "FOR_RACE",
        pit_stop_race_relationships
    )

    create_relationships(
        session, "PitStop", "eventId",
        "Driver", "driverId",
        "BY_DRIVER",
        pit_stop_driver_relationships
    )


# --------------------------------------------------
# 7. VERIFY DATABASE COUNTS
# --------------------------------------------------

def verify_counts(session):

    labels = [
        "Driver", "Constructor", "Circuit", "Season",
        "Status", "Race", "Result", "Qualifying", "PitStop"
    ]

    total_nodes = 0

    print("\n========== NODE COUNTS ==========")

    for label in labels:
        query = f"MATCH (n:{label}) RETURN count(n) AS total"
        count = session.run(query).single()["total"]

        print(f"{label}: {count}")
        total_nodes += count

    relationship_count = session.run(
        "MATCH ()-[r]->() RETURN count(r) AS total"
    ).single()["total"]

    print("\nTotal nodes:", total_nodes)
    print("Total relationships:", relationship_count)


# --------------------------------------------------
# 8. RUN THE PROJECT
# --------------------------------------------------

driver = GraphDatabase.driver(
    URI,
    auth=(USERNAME, PASSWORD)
)

try:
    driver.verify_connectivity()
    print("Connected to Neo4j successfully!")

    with driver.session(database=DATABASE) as session:
        create_constraints(session)

        print("\nStarting knowledge graph import...\n")

        import_knowledge_graph(session)

        print("\nImport completed!")

        verify_counts(session)

finally:
    driver.close()
    print("\nNeo4j connection closed.")

