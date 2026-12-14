"""Library of parameterised Cypher templates (the language model never writes Cypher).

Conventions (Milestone 2 schema, unchanged):
  (Result)-[:FOR_RACE]->(Race), (Result)-[:BY_DRIVER]->(Driver), (Result)-[:FOR_CONSTRUCTOR]->(Constructor),
  (Result)-[:HAS_STATUS]->(Status), (Race)-[:AT_CIRCUIT]->(Circuit), (Race)-[:IN_SEASON]->(Season),
  (Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(...), (PitStop)-[:FOR_RACE|BY_DRIVER]->(...)

Every template
  * takes the extracted entities only as $parameters (never string concatenation),
  * returns named columns (columns starting with "_" carry paths for the subgraph drawing only),
  * ends with LIMIT (and aggregates where the answer is a count / average), so the context stays small,
  * has a `scope` note that is passed to the language model, so answers state what the figures cover.
"""

RESULTS_SCOPE = ("Figures come from the Grand Prix results stored in the knowledge graph (seasons 1950-2024). "
                 "Points are the points recorded for each Grand Prix only: sprint-race points are not in the graph and "
                 "historical dropped-score rules are not applied, so totals can differ from official championship tables. "
                 "Entries count every race the driver/car was entered in the results, including retirements. "
                 "A win is finishing position 1, a podium is positions 1-3.")
QUALI_SCOPE = ("Qualifying sessions are recorded from 1994 (complete from 2003). Pole position = qualifying position 1; "
               "a Q3 appearance means a Q3 time was recorded (knock-out format, 2006 onwards).")
PIT_SCOPE = ("Pit-stop data exists from the 2011 season onwards. Durations are pit-lane times (entry to exit), "
             "not stationary times; stops during red flags can appear as very long stops.")
GRID_SCOPE = ("Places gained = grid slot minus finishing position (positive = gained). Pit-lane starters (grid 0) are left out. "
              "Finishing position includes retired cars at their classified order.")
TEAM_SCOPE = ("A driver's team in a season is the constructor the driver raced for most often that season. A renamed team "
              "(e.g. Racing Point -> Aston Martin) is a different constructor in the graph and therefore counts as a change.")

# Statuses counted as mechanical retirements: the Milestone 1 status mapping (decision D3), passed as a parameter.
MECHANICAL_STATUSES = [
    "Engine", "Gearbox", "Transmission", "Clutch", "Hydraulics", "Electrical", "Radiator", "Suspension", "Brakes",
    "Differential", "Overheating", "Mechanical", "Driver Seat", "Driveshaft", "Fuel pressure", "Water pressure", "Throttle",
    "Steering", "Technical", "Electronics", "Heat shield fire", "Exhaust", "Oil leak", "Water leak", "Fuel pump", "Track rod",
    "Oil pressure", "Engine fire", "Pneumatics", "Fire", "Wheel bearing", "Fuel system", "Oil line", "Launch control", "Fuel",
    "Power loss", "Vibrations", "Drivetrain", "Ignition", "Chassis", "Battery", "Halfshaft", "Crankshaft", "Alternator",
    "Safety belt", "Oil pump", "Fuel leak", "Injection", "Distributor", "Turbo", "CV joint", "Water pump", "Spark plugs",
    "Fuel pipe", "Oil pipe", "Axle", "Water pipe", "Magneto", "Supercharger", "Engine misfire", "Power Unit", "ERS",
    "Brake duct", "Seat", "Cooling system"]

T = {}


def template(name, intent, cypher, params, scope, graph=False, description=""):
    T[name] = {"name": name, "intent": intent, "cypher": cypher.strip(), "params": params, "scope": scope,
               "graph": graph, "description": description}


# =============================================================================== 1. driver performance
template("driver_performance", "driver_performance", """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
MATCH (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE $circuit_id IS NULL OR c.circuitId = $circuit_id
MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WHERE $constructor_id IS NULL OR k.constructorId = $constructor_id
MATCH (res)-[:HAS_STATUS]->(st:Status)
RETURN d.forename + ' ' + d.surname AS driver,
       CASE WHEN $circuit_id IS NULL THEN 'all circuits' ELSE head(collect(DISTINCT c.circuit_name)) END AS circuit_filter,
       CASE WHEN $constructor_id IS NULL THEN 'all teams' ELSE head(collect(DISTINCT k.constructor_name)) END AS team_filter,
       min(s.year) AS first_season, max(s.year) AS last_season,
       count(res) AS race_entries,
       sum(coalesce(res.points, 0)) AS points,
       sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(CASE WHEN res.grid = 1 THEN 1 ELSE 0 END) AS starts_from_pole,
       round(avg(res.positionOrder), 2) AS avg_finish_position,
       min(res.positionOrder) AS best_finish,
       sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified_finishes,
       collect(DISTINCT k.constructor_name)[..6] AS teams
LIMIT 1
""", ["driver_id", "year_from", "year_to", "circuit_id", "constructor_id"], RESULTS_SCOPE,
         description="Points, wins, podiums, average finish of one driver, optionally filtered by seasons, circuit and team "
                     "(hops: Result->Race->Season, Race->Circuit).")

# =============================================================================== 2. constructor performance
template("constructor_performance", "constructor_performance", """
MATCH (k:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
MATCH (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE $circuit_id IS NULL OR c.circuitId = $circuit_id
MATCH (res)-[:HAS_STATUS]->(st:Status)
MATCH (res)-[:BY_DRIVER]->(d:Driver)
WITH k, s, race, res, st, d,
     CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END AS classified,
     CASE WHEN st.status IN $mechanical_statuses THEN 1 ELSE 0 END AS mechanical
RETURN k.constructor_name AS constructor,
       min(s.year) AS first_season, max(s.year) AS last_season,
       count(DISTINCT race) AS races, count(res) AS car_entries,
       sum(coalesce(res.points, 0)) AS points,
       sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums,
       sum(classified) AS classified_finishes,
       round(toFloat(sum(classified)) / count(res), 3) AS finish_rate,
       sum(mechanical) AS mechanical_retirements,
       round(toFloat(sum(mechanical)) / count(res), 3) AS mechanical_retirement_rate,
       collect(DISTINCT d.forename + ' ' + d.surname)[..8] AS drivers
LIMIT 1
""", ["constructor_id", "year_from", "year_to", "circuit_id", "mechanical_statuses"], RESULTS_SCOPE +
         " Reliability: finish_rate = classified finishes / car entries; mechanical retirements use the Milestone 1 status mapping.",
         description="Season points, wins, podiums and reliability (finish rate, mechanical retirements) of one constructor over a period.")

# =============================================================================== 3. head-to-head
template("head_to_head", "head_to_head", """
MATCH (a:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(race:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {driverId: $driver2_id})
WHERE race.year >= $year_from AND race.year <= $year_to
MATCH (ra)-[:FOR_CONSTRUCTOR]->(ca:Constructor), (rb)-[:FOR_CONSTRUCTOR]->(cb:Constructor)
WITH a, b, ra, rb, race, ca, cb
WHERE ($constructor_id IS NULL AND (NOT $teammates_only OR ca = cb))
   OR (ca.constructorId = $constructor_id AND cb.constructorId = $constructor_id)
RETURN a.forename + ' ' + a.surname AS driver_a, b.forename + ' ' + b.surname AS driver_b,
       CASE WHEN $constructor_id IS NULL THEN (CASE WHEN $teammates_only THEN 'as teammates (any team)' ELSE 'all shared races' END)
            ELSE head(collect(DISTINCT ca.constructor_name)) END AS races_considered,
       min(race.year) AS first_season, max(race.year) AS last_season,
       count(race) AS shared_races,
       sum(CASE WHEN ca = cb THEN 1 ELSE 0 END) AS races_as_teammates,
       sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS driver_a_finished_ahead,
       sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS driver_b_finished_ahead,
       sum(coalesce(ra.points, 0)) AS driver_a_points, sum(coalesce(rb.points, 0)) AS driver_b_points,
       sum(CASE WHEN ra.positionOrder <= 3 THEN 1 ELSE 0 END) AS driver_a_podiums,
       sum(CASE WHEN rb.positionOrder <= 3 THEN 1 ELSE 0 END) AS driver_b_podiums
LIMIT 1
""", ["driver_id", "driver2_id", "year_from", "year_to", "constructor_id", "teammates_only"], RESULTS_SCOPE +
         " Head-to-head counts only races in which both drivers have a result; 'ahead' compares finishing order.",
         description="Two drivers compared in the races they shared, optionally only as teammates at one team (two entities).")

# =============================================================================== 4. race result (graph)
template("race_result", "race_result", """
MATCH pc = (race:Race {raceId: $race_id})-[:AT_CIRCUIT]->(c:Circuit)
MATCH pr = (res:Result)-[:FOR_RACE]->(race)
MATCH pd = (res)-[:BY_DRIVER]->(d:Driver)
MATCH pk = (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE ($driver_id IS NULL AND res.positionOrder <= $top_n) OR d.driverId = $driver_id
RETURN race.name AS race, race.year AS season, race.date AS date, c.circuit_name AS circuit,
       res.positionOrder AS finish_position, d.forename + ' ' + d.surname AS driver, k.constructor_name AS constructor,
       res.grid AS grid, res.points AS points, st.status AS status,
       [pc, pr, pd, pk] AS _graph
ORDER BY finish_position
LIMIT 20
""", ["race_id", "top_n", "driver_id"], RESULTS_SCOPE, graph=True,
         description="Winner / podium / top-N (or one driver's finish) of one race.")

# =============================================================================== 5. circuit facts (three templates)
template("circuit_facts", "circuit_info", """
MATCH (c:Circuit {circuitId: $circuit_id})
OPTIONAL MATCH (race:Race)-[:AT_CIRCUIT]->(c)
WHERE race.year >= $year_from AND race.year <= $year_to
RETURN c.circuit_name AS circuit, c.circuit_loc AS location, c.circuit_country AS country,
       c.lat AS latitude, c.lng AS longitude,
       count(race) AS races_held, min(race.year) AS first_season, max(race.year) AS last_season,
       collect(DISTINCT race.name)[..5] AS grand_prix_names
LIMIT 1
""", ["circuit_id", "year_from", "year_to"], "Races held = championship races in the graph at this circuit (1950-2024).",
         description="Location and number of championship races held at a circuit.")
template("circuit_top_winners", "circuit_info", """
MATCH (c:Circuit {circuitId: $circuit_id})<-[:AT_CIRCUIT]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE res.positionOrder = 1 AND race.year >= $year_from AND race.year <= $year_to
RETURN d.forename + ' ' + d.surname AS driver, count(*) AS wins_at_circuit, max(race.year) AS last_win
ORDER BY wins_at_circuit DESC, last_win DESC
LIMIT 5
""", ["circuit_id", "year_from", "year_to"], RESULTS_SCOPE, description="Most successful drivers at a circuit.")
template("circuit_recent_races", "circuit_info", """
MATCH p = (race:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id})
WHERE race.year >= $year_from AND race.year <= $year_to
OPTIONAL MATCH pw = (w:Result)-[:FOR_RACE]->(race)
WHERE w.positionOrder = 1
OPTIONAL MATCH pd = (w)-[:BY_DRIVER]->(d:Driver)
RETURN race.year AS season, race.name AS race, d.forename + ' ' + d.surname AS winner, [p, pw, pd] AS _graph
ORDER BY season DESC
LIMIT 5
""", ["circuit_id", "year_from", "year_to"], RESULTS_SCOPE, graph=True, description="Latest races at a circuit and their winners.")

# =============================================================================== 6. qualifying
template("qualifying_race", "qualifying", """
MATCH pr = (q:Qualifying)-[:FOR_RACE]->(race:Race {raceId: $race_id})
MATCH pd = (q)-[:BY_DRIVER]->(d:Driver)
MATCH pk = (q)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WHERE ($driver_id IS NULL AND q.position <= $top_n) OR d.driverId = $driver_id
RETURN race.year AS season, race.name AS race, q.position AS qualifying_position,
       d.forename + ' ' + d.surname AS driver, k.constructor_name AS constructor, q.q1 AS q1_time, q.q2 AS q2_time, q.q3 AS q3_time,
       [pr, pd, pk] AS _graph
ORDER BY qualifying_position
LIMIT 10
""", ["race_id", "top_n", "driver_id"], QUALI_SCOPE, graph=True, description="Pole sitter and qualifying order of one race.")
template("qualifying_driver", "qualifying", """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
MATCH (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE $circuit_id IS NULL OR c.circuitId = $circuit_id
RETURN d.forename + ' ' + d.surname AS driver,
       CASE WHEN $circuit_id IS NULL THEN 'all circuits' ELSE head(collect(DISTINCT c.circuit_name)) END AS circuit_filter,
       min(s.year) AS first_season, max(s.year) AS last_season,
       count(q) AS qualifying_sessions,
       sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS pole_positions,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances,
       sum(CASE WHEN q.position <= 3 THEN 1 ELSE 0 END) AS top3_qualifying,
       round(avg(q.position), 2) AS avg_qualifying_position,
       min(q.position) AS best_qualifying_position
LIMIT 1
""", ["driver_id", "year_from", "year_to", "circuit_id"], QUALI_SCOPE, description="A driver's poles, Q3 appearances, average qualifying position.")
template("qualifying_leaderboard", "qualifying", """
MATCH (d:Driver)<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE q.position = 1 AND s.year >= $year_from AND s.year <= $year_to
MATCH (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE $circuit_id IS NULL OR c.circuitId = $circuit_id
MATCH (q)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WHERE $constructor_id IS NULL OR k.constructorId = $constructor_id
RETURN d.forename + ' ' + d.surname AS driver, count(q) AS pole_positions, collect(DISTINCT k.constructor_name)[..3] AS teams
ORDER BY pole_positions DESC, driver
LIMIT 5
""", ["year_from", "year_to", "circuit_id", "constructor_id"], QUALI_SCOPE, description="Drivers with the most pole positions in a period.")

# =============================================================================== 7. grid vs finish
template("grid_gains_race", "grid_gains", """
MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor), (res)-[:HAS_STATUS]->(st:Status)
WHERE res.grid > 0 AND ($driver_id IS NULL OR d.driverId = $driver_id)
RETURN race.year AS season, race.name AS race, d.forename + ' ' + d.surname AS driver, k.constructor_name AS constructor,
       res.grid AS grid, res.positionOrder AS finish_position, res.grid - res.positionOrder AS places_gained, st.status AS status
ORDER BY places_gained DESC, finish_position
LIMIT 5
""", ["race_id", "driver_id"], GRID_SCOPE, description="Biggest gains from grid to finish in one race.")
template("grid_gains_driver", "grid_gains", """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE res.grid > 0 AND s.year >= $year_from AND s.year <= $year_to
MATCH (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE $circuit_id IS NULL OR c.circuitId = $circuit_id
WITH d, race, res.grid - res.positionOrder AS gained
ORDER BY gained DESC
WITH d, collect(gained) AS g, collect(toString(race.year) + ' ' + race.name) AS r
RETURN d.forename + ' ' + d.surname AS driver, size(g) AS races_counted,
       reduce(t = 0, x IN g | t + x) AS total_places_gained,
       round(toFloat(reduce(t = 0, x IN g | t + x)) / size(g), 2) AS avg_places_gained_per_race,
       g[0] AS best_single_race_gain, r[0] AS best_gain_race,
       g[size(g) - 1] AS worst_single_race_change, r[size(r) - 1] AS worst_change_race
LIMIT 1
""", ["driver_id", "year_from", "year_to", "circuit_id"], GRID_SCOPE, description="A driver's average grid-to-finish gain over a period.")
template("grid_gains_leaderboard", "grid_gains", """
MATCH (res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE res.grid > 0 AND s.year >= $year_from AND s.year <= $year_to
MATCH (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE $circuit_id IS NULL OR c.circuitId = $circuit_id
MATCH (res)-[:BY_DRIVER]->(d:Driver)
RETURN d.forename + ' ' + d.surname AS driver, toString(race.year) + ' ' + race.name AS race,
       res.grid AS grid, res.positionOrder AS finish_position, res.grid - res.positionOrder AS places_gained
ORDER BY places_gained DESC, finish_position
LIMIT 5
""", ["year_from", "year_to", "circuit_id"], GRID_SCOPE, description="Biggest single-race gains in a period / at a circuit.")

# =============================================================================== 8. pit stops
template("pitstops_race", "pit_stops", """
MATCH pr = (p:PitStop)-[:FOR_RACE]->(race:Race {raceId: $race_id})
MATCH pd = (p)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds IS NOT NULL AND ($driver_id IS NULL OR d.driverId = $driver_id)
RETURN race.year AS season, race.name AS race, d.forename + ' ' + d.surname AS driver,
       p.stop AS stop_number, p.lap AS lap, p.duration AS duration_seconds, [pr, pd] AS _graph
ORDER BY p.milliseconds ASC
LIMIT 5
""", ["race_id", "driver_id"], PIT_SCOPE, graph=True, description="Fastest pit stops of one race.")
template("pitstops_race_summary", "pit_stops", """
MATCH (p:PitStop)-[:FOR_RACE]->(race:Race {raceId: $race_id}), (p)-[:BY_DRIVER]->(d:Driver)
WITH race, d, count(p) AS stops
RETURN race.year AS season, race.name AS race, count(d) AS drivers_who_pitted, sum(stops) AS total_stops,
       round(avg(stops), 2) AS avg_stops_per_driver, max(stops) AS most_stops_by_one_driver
LIMIT 1
""", ["race_id"], PIT_SCOPE, description="Average number of stops per driver in one race.")
template("pitstops_driver", "pit_stops", """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to AND p.milliseconds IS NOT NULL
MATCH (race)-[:AT_CIRCUIT]->(c:Circuit)
WHERE $circuit_id IS NULL OR c.circuitId = $circuit_id
WITH d, p, race ORDER BY p.milliseconds
WITH d, count(p) AS stops, count(DISTINCT race) AS races, percentileCont(p.milliseconds, 0.5) AS median_ms,
     collect(p.milliseconds)[0] AS fastest_ms, collect(toString(race.year) + ' ' + race.name)[0] AS fastest_race
RETURN d.forename + ' ' + d.surname AS driver, races AS races_with_stops, stops AS pit_stops,
       round(toFloat(stops) / races, 2) AS avg_stops_per_race, round(median_ms / 1000.0, 3) AS median_stop_seconds,
       round(fastest_ms / 1000.0, 3) AS fastest_stop_seconds, fastest_race
LIMIT 1
""", ["driver_id", "year_from", "year_to", "circuit_id"], PIT_SCOPE, description="A driver's number of stops and stop times over a period.")
template("pitstops_season", "pit_stops", """
MATCH (p:PitStop)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to AND p.milliseconds IS NOT NULL
MATCH (p)-[:BY_DRIVER]->(d:Driver)
RETURN d.forename + ' ' + d.surname AS driver, toString(race.year) + ' ' + race.name AS race,
       p.lap AS lap, p.duration AS duration_seconds
ORDER BY p.milliseconds ASC
LIMIT 5
""", ["year_from", "year_to"], PIT_SCOPE, description="Fastest pit stops of a season / period.")

# =============================================================================== 9. season standings / history
template("season_driver_standings", "season_standings", """
MATCH (s:Season)<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE s.year >= $year_from AND s.year <= $year_to
WITH d, sum(coalesce(res.points, 0)) AS points, sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums
RETURN d.forename + ' ' + d.surname AS driver, points, wins, podiums
ORDER BY points DESC, wins DESC
LIMIT $top_n
""", ["year_from", "year_to", "top_n"], RESULTS_SCOPE, description="Drivers ranked by Grand Prix points in a season / period.")
template("season_constructor_standings", "season_standings", """
MATCH (s:Season)<-[:IN_SEASON]-(race:Race)<-[:FOR_RACE]-(res:Result)-[:FOR_CONSTRUCTOR]->(k:Constructor)
WHERE s.year >= $year_from AND s.year <= $year_to
WITH k, sum(coalesce(res.points, 0)) AS points, sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins
RETURN k.constructor_name AS constructor, points, wins
ORDER BY points DESC, wins DESC
LIMIT 3
""", ["year_from", "year_to"], RESULTS_SCOPE, description="Constructors ranked by Grand Prix points.")
template("season_summary", "season_standings", """
MATCH (s:Season)<-[:IN_SEASON]-(race:Race)
WHERE s.year >= $year_from AND s.year <= $year_to
OPTIONAL MATCH (race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(k:Constructor)
RETURN min(s.year) AS first_season, max(s.year) AS last_season, count(DISTINCT race) AS races,
       count(DISTINCT d) AS drivers_with_results, count(DISTINCT k) AS constructors
LIMIT 1
""", ["year_from", "year_to"], RESULTS_SCOPE + " Drivers counted are all drivers with a result row, including non-qualifiers in early seasons.",
         description="Number of races, drivers and constructors in a season.")

# =============================================================================== 10. team changes
template("team_changes_between", "team_changes", """
MATCH (d:Driver)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season), (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE s.year IN [$year_from, $year_to] AND ($driver_id IS NULL OR d.driverId = $driver_id)
WITH d, s.year AS year, c, count(res) AS entries
ORDER BY d.driverId, year, entries DESC, c.constructorId
WITH d, year, collect(c.constructor_name)[0] AS team
WITH d, collect({year: year, team: team}) AS by_year
WITH d, [x IN by_year WHERE x.year = $year_from | x.team][0] AS team_before,
        [x IN by_year WHERE x.year = $year_to | x.team][0] AS team_after
WHERE team_before IS NOT NULL AND team_after IS NOT NULL AND team_before <> team_after
RETURN d.forename + ' ' + d.surname AS driver, $year_from AS season_before, team_before, $year_to AS season_after, team_after
ORDER BY driver
LIMIT 25
""", ["year_from", "year_to", "driver_id"], TEAM_SCOPE, description="Drivers whose team differs between two seasons.")
template("driver_team_history", "team_changes", """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season)
WHERE s.year >= $year_from AND s.year <= $year_to
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, c, min(s.year) AS from_season, max(s.year) AS to_season, count(res) AS entries
RETURN d.forename + ' ' + d.surname AS driver, c.constructor_name AS team, from_season, to_season, entries
ORDER BY from_season, to_season
LIMIT 20
""", ["driver_id", "year_from", "year_to"], TEAM_SCOPE, description="The teams a driver raced for, with seasons.")

# =============================================================================== 11. driver profile (extra intent)
template("driver_profile", "driver_profile", """
MATCH (d:Driver {driverId: $driver_id})
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)
WITH d, race ORDER BY race.date
WITH d, collect(race) AS races
RETURN d.forename + ' ' + d.surname AS driver, d.code AS code, d.number AS permanent_number, d.nationality AS nationality,
       d.dob AS date_of_birth, size(races) AS race_entries,
       CASE WHEN size(races) > 0 THEN toString(races[0].year) + ' ' + races[0].name END AS first_race,
       CASE WHEN size(races) > 0 THEN toString(races[-1].year) + ' ' + races[-1].name END AS last_race_in_data
LIMIT 1
""", ["driver_id"], "Profile facts stored on the Driver node; first/last race from the results in the graph (1950-2024).",
         description="Nationality, date of birth, code, number, first and last race of a driver.")
template("driver_teams_graph", "driver_profile", """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res)-[:FOR_RACE]->(race:Race)
WITH d, c, res, race ORDER BY race.date
WITH d, c, collect(res)[0] AS first_res, count(res) AS entries, min(race.year) AS from_season, max(race.year) AS to_season
MATCH p = (d)<-[:BY_DRIVER]-(first_res)-[:FOR_CONSTRUCTOR]->(c)
RETURN c.constructor_name AS team, from_season, to_season, entries, p AS _graph
ORDER BY from_season
LIMIT 15
""", ["driver_id"], RESULTS_SCOPE, graph=True, description="Teams of a driver (first result for each team drawn as a path).")

# =============================================================================== pre-race facts for the prediction explainer
# All restricted to races whose date is strictly before the scored race ($before_date).
template("pre_driver_circuit_record", "predict_podium", """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(c:Circuit {circuitId: $circuit_id})
WHERE race.date < $before_date
RETURN d.forename + ' ' + d.surname AS driver, c.circuit_name AS circuit, count(res) AS previous_starts_at_circuit,
       sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS previous_wins_at_circuit,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS previous_podiums_at_circuit,
       min(res.positionOrder) AS best_previous_finish_at_circuit, max(race.year) AS last_visit
LIMIT 1
""", ["driver_id", "circuit_id", "before_date"], "Only races before the scored race.")
template("pre_constructor_reliability", "predict_podium", """
MATCH (k:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(race:Race)
WHERE race.date < $before_date
MATCH (res)-[:HAS_STATUS]->(st:Status)
WITH k, res, race, st ORDER BY race.date DESC LIMIT 20
RETURN k.constructor_name AS constructor, count(res) AS last_car_entries_considered,
       sum(CASE WHEN st.status = 'Finished' OR st.status STARTS WITH '+' THEN 1 ELSE 0 END) AS classified_finishes,
       sum(CASE WHEN st.status IN $mechanical_statuses THEN 1 ELSE 0 END) AS mechanical_retirements,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums
LIMIT 1
""", ["constructor_id", "before_date", "mechanical_statuses"], "The team's last 20 car entries before the scored race.")
template("pre_driver_season_so_far", "predict_podium", """
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(s:Season {year: $year})
WHERE race.date < $before_date
RETURN d.forename + ' ' + d.surname AS driver, count(res) AS races_so_far_this_season, sum(coalesce(res.points, 0)) AS points_so_far,
       sum(CASE WHEN res.positionOrder = 1 THEN 1 ELSE 0 END) AS wins_so_far,
       sum(CASE WHEN res.positionOrder <= 3 THEN 1 ELSE 0 END) AS podiums_so_far
LIMIT 1
""", ["driver_id", "year", "before_date"], "The driver's results earlier in the same season.")


# Which templates answer an intent, chosen from the entities that are present.
def select_templates(intent, slots):
    has = lambda k: slots.get(k) is not None
    if intent == "driver_performance":
        return ["driver_performance"]
    if intent == "constructor_performance":
        return ["constructor_performance"]
    if intent == "head_to_head":
        return ["head_to_head"]
    if intent == "race_result":
        return ["race_result"]
    if intent == "circuit_info":
        return ["circuit_facts", "circuit_top_winners", "circuit_recent_races"]
    if intent == "qualifying":
        if has("race_id"):
            return ["qualifying_race"]
        if has("driver_id"):
            return ["qualifying_driver"]
        return ["qualifying_leaderboard"]
    if intent == "grid_gains":
        if has("race_id"):
            return ["grid_gains_race"]
        if has("driver_id"):
            return ["grid_gains_driver"]
        return ["grid_gains_leaderboard"]
    if intent == "pit_stops":
        if has("race_id"):
            return ["pitstops_race", "pitstops_race_summary"]
        if has("driver_id"):
            return ["pitstops_driver"]
        return ["pitstops_season"]
    if intent == "season_standings":
        return ["season_driver_standings", "season_constructor_standings", "season_summary"]
    if intent == "team_changes":
        if has("driver_id") and not slots.get("two_seasons"):
            return ["driver_team_history"]
        return ["team_changes_between"]
    if intent == "driver_profile":
        return ["driver_profile", "driver_teams_graph"]
    return []
