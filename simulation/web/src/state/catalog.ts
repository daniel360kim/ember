/** Lists and descriptions that every page needs and that change rarely or never. */

import { api } from "../api/client";
import { fetchQuery, invalidate, useQuery } from "./query";

export const useMeta = () => useQuery("meta", api.meta);
export const useSchemas = () => useQuery("schemas", api.schemas);
export const useChannels = () => useQuery("channels", api.channels);
export const useParameters = () => useQuery("parameters", api.parameters);
export const useMaterials = () => useQuery("materials", api.materials);
export const useVehicles = () => useQuery("vehicles", api.vehicles.list);

export const fetchChannels = () => fetchQuery("channels", api.channels);
export const fetchVehicles = () => fetchQuery("vehicles", api.vehicles.list);
/** After saving, creating or deleting a vehicle. */
export const refreshVehicles = () => invalidate("vehicles");

/** Aerodynamic databases of the workspace, which a vehicle can fly with. */
export const useDatabases = () => useQuery("aero:databases", api.aero.databases);
export const refreshDatabases = () => invalidate("aero:databases");
