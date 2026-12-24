import type { ComponentProps } from "react";
import { navigate } from "../../../app/router";
import { JobHead as RunHead } from "../../../domain/JobHead";

interface JobHeadProps extends Omit<ComponentProps<typeof RunHead>, "onBack"> {
  /** View to go to when the run is gone, and for another one. */
  view: "tune" | "compare";
}

/** Name and state of a job of this page, and what can be done with it. */
export const JobHead = ({ view, ...props }: JobHeadProps) => <RunHead {...props} onBack={() => navigate("control", [], { view })} />;
