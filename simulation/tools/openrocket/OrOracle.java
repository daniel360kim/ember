import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.Logger;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import info.openrocket.core.aerodynamics.AerodynamicForces;
import info.openrocket.core.aerodynamics.BarrowmanCalculator;
import info.openrocket.core.aerodynamics.FlightConditions;
import info.openrocket.core.document.OpenRocketDocument;
import info.openrocket.core.document.Simulation;
import info.openrocket.core.file.GeneralRocketLoader;
import info.openrocket.core.logging.WarningSet;
import info.openrocket.core.masscalc.MassCalculator;
import info.openrocket.core.masscalc.RigidBody;
import info.openrocket.core.models.atmosphere.AtmosphericConditions;
import info.openrocket.core.models.atmosphere.ExtendedISAModel;
import info.openrocket.core.models.gravity.GravityModelType;
import info.openrocket.core.models.wind.PinkNoiseWindModel;
import info.openrocket.core.models.wind.WindModelType;
import info.openrocket.core.motor.MotorConfiguration;
import info.openrocket.core.motor.ThrustCurveMotor;
import info.openrocket.core.rocketcomponent.ComponentAssembly;
import info.openrocket.core.rocketcomponent.FlightConfiguration;
import info.openrocket.core.rocketcomponent.FlightConfigurationId;
import info.openrocket.core.rocketcomponent.Rocket;
import info.openrocket.core.rocketcomponent.RocketComponent;
import info.openrocket.core.rocketcomponent.SymmetricComponent;
import info.openrocket.core.simulation.FlightData;
import info.openrocket.core.simulation.FlightDataBranch;
import info.openrocket.core.simulation.FlightDataType;
import info.openrocket.core.simulation.FlightEvent;
import info.openrocket.core.simulation.SimulationOptions;
import info.openrocket.core.startup.OpenRocketCore;
import info.openrocket.core.util.BuildProperties;
import info.openrocket.core.util.Coordinate;
import info.openrocket.core.util.CoordinateIF;
import info.openrocket.core.util.GeodeticComputationStrategy;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.slf4j.LoggerFactory;

/**
 * Headless OpenRocket for validating Ember against it.
 *
 * <p>Reads one JSON request per line on stdin and writes one JSON response per line on stdout:
 * {"result": ...} or {"error": "..."}. Commands are "describe", "aero" and "simulate"; the
 * Python side, ember_sim/validation/openrocket.py, documents the fields and converts them to
 * Ember's conventions. Everything here stays in OpenRocket's own: SI units, x aft from the nose.
 *
 * <p>Uses only OpenRocket's public API and contains none of its code. OpenRocket is GPL-3, so
 * it is run as a separate process and is not a dependency of Ember.
 */
public final class OrOracle {
	private static final Gson GSON = new GsonBuilder().serializeSpecialFloatingPointValues().serializeNulls().create();

	public static void main(String[] args) throws IOException {
		PrintStream out = new PrintStream(System.out, true, StandardCharsets.UTF_8);
		System.setOut(System.err); // keep library chatter out of the JSON stream
		((Logger) LoggerFactory.getLogger(org.slf4j.Logger.ROOT_LOGGER_NAME)).setLevel(Level.ERROR);
		OpenRocketCore.initialize();

		BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
		for (String line = in.readLine(); line != null; line = in.readLine()) {
			if (!line.isBlank()) {
				out.println(GSON.toJson(respond(line)));
			}
		}
		System.exit(0); // OpenRocket's database loaders leave threads behind
	}

	private static JsonObject respond(String line) {
		JsonObject response = new JsonObject();
		try {
			response.add("result", run(JsonParser.parseString(line).getAsJsonObject()));
		} catch (Exception e) {
			e.printStackTrace();
			response.addProperty("error", e.getMessage() != null ? e.getMessage() : e.toString());
		}
		return response;
	}

	private static JsonObject run(JsonObject request) throws Exception {
		GeneralRocketLoader loader = new GeneralRocketLoader(new File(request.get("file").getAsString()));
		OpenRocketDocument document = loader.load();
		JsonObject result = switch (request.get("command").getAsString()) {
			case "describe" -> describe(document);
			case "aero" -> aero(document, request);
			case "simulate" -> simulate(document, request);
			default -> throw new IllegalArgumentException("unknown command " + request.get("command"));
		};
		result.addProperty("openrocket", BuildProperties.getVersion());
		result.add("load_warnings", texts(loader.getWarnings()));
		return result;
	}

	// --- describe -------------------------------------------------------------------------

	private static JsonObject describe(OpenRocketDocument document) {
		Rocket rocket = document.getRocket();
		JsonObject result = new JsonObject();
		result.addProperty("name", rocket.getName());
		JsonArray configurations = new JsonArray();
		for (FlightConfigurationId id : configurations(rocket)) {
			configurations.add(configuration(rocket.getFlightConfiguration(id)));
		}
		result.add("configurations", configurations);
		result.addProperty("selected", rocket.getSelectedConfiguration().getId().key.toString());

		JsonArray components = new JsonArray();
		for (RocketComponent c : rocket.getAllChildren()) {
			components.add(component(c));
		}
		result.add("components", components);

		JsonArray simulations = new JsonArray();
		for (Simulation s : document.getSimulations()) {
			JsonObject o = new JsonObject();
			o.addProperty("name", s.getName());
			o.addProperty("configuration", s.getId().key.toString());
			o.add("conditions", conditions(s.getOptions()));
			if (s.getSimulatedData() != null) {
				o.add("stored_summary", summary(s.getSimulatedData()));
			}
			simulations.add(o);
		}
		result.add("simulations", simulations);
		return result;
	}

	/** The flight configurations of the file, or the unnamed one that OpenRocket gives a rocket without any. */
	private static List<FlightConfigurationId> configurations(Rocket rocket) {
		List<FlightConfigurationId> ids = rocket.getIds();
		return ids.isEmpty() ? List.of(rocket.getSelectedConfiguration().getId()) : ids;
	}

	private static JsonObject configuration(FlightConfiguration config) {
		JsonObject o = reference(config);
		JsonObject mass = new JsonObject();
		mass.add("empty", rigidBody(MassCalculator.calculateStructure(config)));
		mass.add("launch", rigidBody(MassCalculator.calculateLaunch(config)));
		mass.add("burnout", rigidBody(MassCalculator.calculateBurnout(config)));
		mass.add("motors", rigidBody(MassCalculator.calculateMotor(config)));
		o.add("mass", mass);
		JsonArray motors = new JsonArray();
		for (MotorConfiguration m : config.getAllMotors()) {
			if (m.getMotor() instanceof ThrustCurveMotor motor) {
				motors.add(motor(m, motor));
			}
		}
		o.add("motors", motors);
		return o;
	}

	/** Identity and reference quantities; every command returns them so coefficients can be converted. */
	private static JsonObject reference(FlightConfiguration config) {
		double fore = Double.POSITIVE_INFINITY;
		double aft = Double.NEGATIVE_INFINITY;
		for (RocketComponent c : config.getCoreComponents()) {
			if (c instanceof SymmetricComponent && config.isComponentActive(c)) {
				double x = c.toAbsolute(Coordinate.NUL)[0].getX();
				fore = Math.min(fore, x);
				aft = Math.max(aft, x + c.getLength());
			}
		}
		JsonObject o = new JsonObject();
		o.addProperty("id", config.getId().key.toString());
		o.addProperty("name", config.getName());
		o.addProperty("reference_diameter", config.getReferenceLength());
		o.addProperty("reference_area", config.getReferenceArea());
		o.addProperty("body_fore_x", fore);
		o.addProperty("body_aft_x", aft);
		o.addProperty("aerodynamic_length", config.getLengthAerodynamic());
		return o;
	}

	private static JsonObject rigidBody(RigidBody body) {
		JsonObject o = new JsonObject();
		o.addProperty("mass", body.getMass());
		o.add("cg", vector(body.getCM()));
		o.add("inertia", numbers(new double[] {body.getIxx(), body.getIyy(), body.getIzz()}));
		return o;
	}

	private static JsonObject motor(MotorConfiguration mounted, ThrustCurveMotor motor) {
		RocketComponent mount = (RocketComponent) mounted.getMount();
		JsonObject o = new JsonObject();
		o.addProperty("mount", mount.getName());
		o.addProperty("designation", motor.getDesignation());
		o.addProperty("common_name", motor.getCommonName());
		o.addProperty("manufacturer", motor.getManufacturer().getDisplayName());
		o.addProperty("digest", motor.getDigest());
		o.addProperty("type", motor.getMotorType().name());
		o.addProperty("diameter", motor.getDiameter());
		o.addProperty("length", motor.getLength());
		o.addProperty("launch_mass", motor.getLaunchMass());
		o.addProperty("burnout_mass", motor.getBurnoutMass());
		o.addProperty("total_impulse", motor.getTotalImpulseEstimate());
		o.addProperty("burn_time", motor.getBurnTimeEstimate());
		o.addProperty("nozzle_exit_diameter", mounted.getNozzleExitDiameter());
		o.addProperty("ignition_event", mounted.getIgnitionEvent().name());
		o.addProperty("ignition_delay", mounted.getIgnitionDelay());
		o.addProperty("ejection_delay", mounted.getEjectionDelay());
		JsonArray fore = new JsonArray();
		for (CoordinateIF p : mount.getComponentLocations()) {
			fore.add(vector(p.add(mounted.getX(), 0, 0)));
		}
		o.add("fore_positions", fore);

		JsonArray cg = new JsonArray();
		JsonArray mass = new JsonArray();
		for (CoordinateIF p : motor.getCGPoints()) {
			cg.add(p.getX());
			mass.add(p.getWeight());
		}
		o.add("time", numbers(motor.getTimePoints()));
		o.add("thrust", numbers(motor.getThrustPoints()));
		o.add("cg_from_fore", cg);
		o.add("mass", mass);
		return o;
	}

	private static JsonObject component(RocketComponent c) {
		JsonObject o = new JsonObject();
		o.addProperty("name", c.getName());
		o.addProperty("type", c.getClass().getSimpleName());
		o.addProperty("parent", c.getParent().getName());
		o.addProperty("stage", c.getStageNumber());
		o.addProperty("length", c.getLength());
		JsonArray positions = new JsonArray();
		for (CoordinateIF p : c.getComponentLocations()) {
			positions.add(vector(p));
		}
		o.add("fore_positions", positions);
		// One component mass covers the component's own instances (fins, rings, clusters) but not the
		// copies its parents make; an override with subcomponents absorbs the mass of its children.
		double copies = (double) positions.size() / c.getInstanceCount();
		o.addProperty("mass", c.getMassOverriddenBy() == null ? copies * c.getMass() : 0);
		o.addProperty("computed_mass", copies * c.getComponentMass());
		o.addProperty("cg_from_fore", c.getCG().getX());
		o.addProperty("mass_overridden", c.isMassOverridden());
		return o;
	}

	// --- aero -----------------------------------------------------------------------------

	private static JsonObject aero(OpenRocketDocument document, JsonObject request) {
		FlightConfiguration config = select(document.getRocket(), request.get("configuration"));
		BarrowmanCalculator calculator = new BarrowmanCalculator();
		WarningSet warnings = new WarningSet();
		FlightConditions at = new FlightConditions(config);
		at.setAtmosphericConditions(air(request));
		at.setTheta(number(request, "theta", 0));
		at.setRollRate(number(request, "roll_rate", 0));
		at.setPitchRate(number(request, "pitch_rate", 0));
		at.setPitchCenter(MassCalculator.calculateLaunch(config).getCM());
		double exhaust = number(request, "exhaust_area", 0);
		if (exhaust > 0) {
			at.setThrustingNozzleExitAreas(Map.of(config.getBottomStage(), exhaust));
		}

		JsonArray machs = request.getAsJsonArray("mach");
		JsonArray alphas = request.getAsJsonArray("alpha");
		boolean byComponent = request.has("by_component") && request.get("by_component").getAsBoolean();
		JsonArray points = new JsonArray();
		for (JsonElement mach : machs) {
			at.setMach(mach.getAsDouble());
			for (JsonElement alpha : alphas) {
				at.setAOA(alpha.getAsDouble());
				JsonObject point = coefficients(calculator.getAerodynamicForces(config, at, warnings), 1);
				if (byComponent) {
					point.add("components", componentCoefficients(calculator, config, at));
				}
				points.add(point);
			}
		}
		JsonObject result = reference(config);
		result.add("points", points); // alpha varies fastest
		AtmosphericConditions air = at.getAtmosphericConditions();
		result.addProperty("sound_speed", air.getMachSpeed());
		result.addProperty("kinematic_viscosity", air.getKinematicViscosity());
		result.addProperty("density", air.getDensity());
		result.add("warnings", texts(warnings));
		return result;
	}

	private static AtmosphericConditions air(JsonObject request) {
		AtmosphericConditions standard = new ExtendedISAModel().getConditions(number(request, "altitude", 0));
		return new AtmosphericConditions(number(request, "temperature", standard.getTemperature()),
				number(request, "pressure", standard.getPressure()));
	}

	/** {@code drag_count}: OpenRocket reports component drag per instance but normal force for all of them. */
	private static JsonObject coefficients(AerodynamicForces f, int dragCount) {
		JsonObject o = new JsonObject();
		o.addProperty("cd", dragCount * f.getCD());
		o.addProperty("cd_friction", dragCount * f.getFrictionCD());
		o.addProperty("cd_pressure", dragCount * f.getPressureCD());
		o.addProperty("cd_base", dragCount * f.getBaseCD());
		o.addProperty("cd_override", dragCount * f.getOverrideCD());
		o.addProperty("ca", dragCount * f.getCDaxial());
		o.addProperty("cn", f.getCN());
		o.addProperty("cn_alpha", f.getCP().getWeight());
		o.addProperty("cp_x", f.getCP().getX());
		o.addProperty("cm_nose", f.getCm());
		o.addProperty("cl", f.getCroll());
		o.addProperty("cl_forcing", f.getCrollForce());
		o.addProperty("cl_damping", f.getCrollDamp());
		return o;
	}

	private static JsonObject componentCoefficients(BarrowmanCalculator calculator, FlightConfiguration config,
			FlightConditions at) {
		JsonObject byName = new JsonObject();
		for (Map.Entry<RocketComponent, AerodynamicForces> e : calculator.getForceAnalysis(config, at, null).entrySet()) {
			RocketComponent c = e.getKey();
			if (!(c instanceof ComponentAssembly)) {
				byName.add(uniqueKey(byName, c.getName()), coefficients(e.getValue(), config.getActiveInstances().count(c)));
			}
		}
		return byName;
	}

	private static String uniqueKey(JsonObject o, String name) {
		String key = name;
		for (int i = 2; o.has(key); i++) {
			key = name + " " + i;
		}
		return key;
	}

	// --- simulate -------------------------------------------------------------------------

	private static JsonObject simulate(OpenRocketDocument document, JsonObject request) throws Exception {
		Simulation simulation = simulationToRun(document, request);
		apply(request.getAsJsonObject("conditions"), simulation.getOptions());
		simulation.simulate();

		FlightData data = simulation.getSimulatedData();
		JsonObject result = reference(simulation.getActiveConfiguration());
		result.add("conditions", conditions(simulation.getOptions()));
		result.add("summary", summary(data));
		JsonArray branches = new JsonArray();
		for (FlightDataBranch b : data.getBranches()) {
			branches.add(branch(b));
		}
		result.add("branches", branches);
		result.add("warnings", texts(data.getWarningSet()));
		return result;
	}

	/** A simulation stored in the file, or a fresh one in still standard air on a vertical rail. */
	private static Simulation simulationToRun(OpenRocketDocument document, JsonObject request) {
		JsonElement stored = request.get("simulation");
		if (stored != null && !stored.isJsonNull()) {
			return storedSimulation(document.getSimulations(), stored).copy();
		}
		Simulation simulation = new Simulation(document, document.getRocket());
		simulation.setFlightConfigurationId(select(document.getRocket(), request.get("configuration")).getId());
		SimulationOptions o = simulation.getOptions();
		o.setWindModelType(WindModelType.AVERAGE);
		o.getAverageWindModel().setAverage(0);
		o.getAverageWindModel().setStandardDeviation(0);
		o.setLaunchIntoWind(false);
		o.setLaunchRodAngle(0);
		return simulation;
	}

	private static Simulation storedSimulation(List<Simulation> simulations, JsonElement which) {
		if (which.getAsJsonPrimitive().isNumber()) {
			int i = which.getAsInt();
			if (i >= 0 && i < simulations.size()) {
				return simulations.get(i);
			}
		}
		for (Simulation s : simulations) {
			if (s.getName().equals(which.getAsString())) {
				return s;
			}
		}
		throw new IllegalArgumentException("no simulation " + which + "; the file has "
				+ simulations.stream().map(Simulation::getName).toList());
	}

	/** Overwrites the options named in {@code c} and leaves the others alone. */
	private static void apply(JsonObject c, SimulationOptions o) {
		PinkNoiseWindModel wind = o.getAverageWindModel();
		if (c.has("wind_speed") || c.has("wind_deviation") || c.has("wind_from")) {
			o.setWindModelType(WindModelType.AVERAGE);
			wind.setAveragePreservingStandardDeviation(number(c, "wind_speed", wind.getAverage()));
			wind.setStandardDeviation(number(c, "wind_deviation", wind.getStandardDeviation()));
			wind.setDirection(number(c, "wind_from", wind.getDirection()));
		}
		o.setLaunchRodLength(number(c, "rail_length", o.getLaunchRodLength()));
		o.setLaunchRodAngle(number(c, "rail_angle", o.getLaunchRodAngle()));
		if (c.has("rail_direction")) {
			o.setLaunchIntoWind(false);
			o.setLaunchRodDirection(c.get("rail_direction").getAsDouble());
		}
		o.setLaunchLatitude(number(c, "latitude", o.getLaunchLatitude()));
		o.setLaunchLongitude(number(c, "longitude", o.getLaunchLongitude()));
		o.setLaunchAltitude(number(c, "altitude", o.getLaunchAltitude()));
		if (c.has("temperature") || c.has("pressure") || c.has("relative_humidity")) {
			o.setISAAtmosphere(false);
			o.setLaunchTemperature(number(c, "temperature", o.getLaunchTemperature()));
			o.setLaunchPressure(number(c, "pressure", o.getLaunchPressure()));
			o.setLaunchRelativeHumidity(number(c, "relative_humidity", o.getLaunchRelativeHumidity()));
		}
		if (c.has("gravity")) {
			o.setGravityModelType(GravityModelType.CONSTANT);
			o.setConstantGravity(c.get("gravity").getAsDouble());
		}
		if (c.has("geodetic")) {
			o.setGeodeticComputation(GeodeticComputationStrategy.valueOf(c.get("geodetic").getAsString()));
		}
		o.setTimeStep(number(c, "time_step", o.getTimeStep()));
		o.setMaxSimulationTime(number(c, "max_time", o.getMaxSimulationTime()));
		o.setRandomSeedFixed(true);
		o.setRandomSeed((int) number(c, "seed", 0));
	}

	private static JsonObject conditions(SimulationOptions o) {
		JsonObject c = new JsonObject();
		PinkNoiseWindModel wind = o.getAverageWindModel();
		c.addProperty("wind_model", o.getWindModelType().name());
		c.addProperty("wind_speed", wind.getAverage());
		c.addProperty("wind_deviation", wind.getStandardDeviation());
		c.addProperty("wind_from", wind.getDirection());
		c.addProperty("rail_length", o.getLaunchRodLength());
		c.addProperty("rail_angle", o.getLaunchRodAngle());
		c.addProperty("rail_direction", o.getLaunchRodDirection());
		c.addProperty("latitude", o.getLaunchLatitude());
		c.addProperty("longitude", o.getLaunchLongitude());
		c.addProperty("altitude", o.getLaunchAltitude());
		c.addProperty("isa", o.isISAAtmosphere());
		c.addProperty("temperature", o.getLaunchTemperature());
		c.addProperty("pressure", o.getLaunchPressure());
		c.addProperty("relative_humidity", o.getLaunchRelativeHumidity());
		c.addProperty("gravity_model", o.getGravityModelType().name());
		c.addProperty("geodetic", o.getGeodeticComputation().name());
		c.addProperty("time_step", o.getTimeStep());
		return c;
	}

	private static JsonObject summary(FlightData d) {
		JsonObject o = new JsonObject();
		o.addProperty("apogee", d.getMaxAltitude());
		o.addProperty("time_to_apogee", d.getTimeToApogee());
		o.addProperty("max_velocity", d.getMaxVelocity());
		o.addProperty("max_mach", d.getMaxMachNumber());
		o.addProperty("max_acceleration", d.getMaxAcceleration());
		o.addProperty("rail_exit_velocity", d.getLaunchRodVelocity());
		o.addProperty("deployment_velocity", d.getDeploymentVelocity());
		o.addProperty("landing_velocity", d.getGroundHitVelocity());
		o.addProperty("flight_time", d.getFlightTime());
		o.addProperty("optimum_delay", d.getOptimumDelay());
		return o;
	}

	private static JsonObject branch(FlightDataBranch branch) {
		JsonObject o = new JsonObject();
		o.addProperty("name", branch.getName());
		JsonArray events = new JsonArray();
		for (FlightEvent e : branch.getEvents()) {
			JsonObject event = new JsonObject();
			event.addProperty("type", e.getType().name());
			event.addProperty("time", e.getTime());
			event.addProperty("source", e.getSource() != null ? e.getSource().getName() : null);
			events.add(event);
		}
		o.add("events", events);
		JsonObject history = new JsonObject();
		for (FlightDataType type : branch.getTypes()) {
			history.add(type.getSaveKey(), GSON.toJsonTree(branch.get(type)));
		}
		o.add("history", history);
		return o;
	}

	// --- helpers --------------------------------------------------------------------------

	/** By name, id, or position in the file; the configuration selected in the file when absent. */
	private static FlightConfiguration select(Rocket rocket, JsonElement which) {
		if (which == null || which.isJsonNull()) {
			return rocket.getSelectedConfiguration();
		}
		List<FlightConfigurationId> ids = configurations(rocket);
		if (which.getAsJsonPrimitive().isNumber()) {
			int i = which.getAsInt();
			if (i >= 0 && i < ids.size()) {
				return rocket.getFlightConfiguration(ids.get(i));
			}
		}
		for (FlightConfigurationId id : ids) {
			FlightConfiguration config = rocket.getFlightConfiguration(id);
			if (id.key.toString().equals(which.getAsString()) || config.getName().equals(which.getAsString())) {
				return config;
			}
		}
		throw new IllegalArgumentException("no flight configuration " + which + "; the file has "
				+ ids.stream().map(id -> rocket.getFlightConfiguration(id).getName()).toList());
	}

	private static double number(JsonObject o, String key, double fallback) {
		JsonElement e = o.get(key);
		return e == null || e.isJsonNull() ? fallback : e.getAsDouble();
	}

	private static JsonArray numbers(double[] values) {
		JsonArray a = new JsonArray(values.length);
		for (double v : values) {
			a.add(v);
		}
		return a;
	}

	private static JsonArray vector(CoordinateIF c) {
		return numbers(new double[] {c.getX(), c.getY(), c.getZ()});
	}

	private static JsonArray texts(WarningSet warnings) {
		JsonArray a = new JsonArray();
		warnings.forEach(w -> a.add(w.toString()));
		return a;
	}
}
