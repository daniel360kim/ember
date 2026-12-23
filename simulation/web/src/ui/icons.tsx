import type { ReactNode, SVGProps } from "react";

/**
 * Icons on a 16 px grid: 1.3 px strokes, round caps, current colour. They are decoration
 * next to a label; a control that shows only an icon gets its name from IconButton.
 */
export type IconProps = SVGProps<SVGSVGElement> & { size?: number };
export type Icon = (props: IconProps) => ReactNode;

const icon = (shape: ReactNode): Icon =>
  function Icon({ size = 16, ...props }) {
    return (
      <svg
        width={size}
        height={size}
        viewBox="0 0 16 16"
        fill="none"
        stroke="currentColor"
        strokeWidth={1.3}
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden
        {...props}
      >
        {shape}
      </svg>
    );
  };

const path = (d: string): Icon => icon(<path d={d} />);
const solid = (d: string): Icon => icon(<path d={d} fill="currentColor" stroke="none" />);

// Pages
export const OverviewIcon = path("M2.5 2.5H7v6H2.5zM9.5 2.5h4V6h-4zM9.5 8.5h4v5h-4zM2.5 11H7v2.5H2.5z");
export const DesignIcon = path("M8 1.5c1.7 1.6 2.4 3.3 2.4 5.1v5.2H5.6V6.6c0-1.8.7-3.5 2.4-5.1zM5.6 8.3 3.2 11v2.4l2.4-1.6M10.4 8.3l2.4 2.7v2.4l-2.4-1.6M8 13.6v1.1");
export const AeroIcon = path("M1.5 5.2h6.9c1.3 0 2.1-.7 2.1-1.7 0-.9-.7-1.5-1.5-1.5-.7 0-1.2.4-1.4.9M1.5 8h10.9c1.2 0 2-.7 2-1.7 0-.9-.7-1.5-1.5-1.5M1.5 10.8h7.6c1.1 0 1.8.7 1.8 1.6 0 .9-.7 1.6-1.6 1.6-.7 0-1.2-.4-1.4-1");
export const FlyIcon = icon(
  <>
    <path d="M2.5 13.5C3.2 7 5.6 3.6 8.3 3.6c2.4 0 4.2 2.6 5.2 7.4M1.5 13.5h13" />
    <circle cx="8.3" cy="3.6" r="1.3" fill="currentColor" stroke="none" />
  </>,
);
export const ControlIcon = path("M5.5 3h5v4.4h-5zM1.5 5.2h4M10.5 5.2h4M12.6 5.2v7.3H3.4V8.2M1.8 9.7l1.6-1.6L5 9.7");
export const TrainIcon = icon(
  <>
    <path d="m4.2 4.9 2.5 2M4.2 11.1l2.5-2M9.3 6.9l2.5-2M9.3 9.1l2.5 2" />
    <circle cx="3" cy="4" r="1.5" />
    <circle cx="3" cy="12" r="1.5" />
    <circle cx="8" cy="8" r="1.7" />
    <circle cx="13" cy="4" r="1.5" />
    <circle cx="13" cy="12" r="1.5" />
  </>,
);
export const RunsIcon = path("M6 3.8h8M6 8h8M6 12.2h8M2.2 2.7l1.7 1.1-1.7 1.1zM2.2 6.9 3.9 8 2.2 9.1zM2.2 11.1l1.7 1.1-1.7 1.1z");
export const DeployIcon = path("M4.5 4.5h7v7h-7zM6.6 6.6h2.8v2.8H6.6zM6.3 2v2.5M9.7 2v2.5M6.3 11.5V14M9.7 11.5V14M2 6.3h2.5M2 9.7h2.5M11.5 6.3H14M11.5 9.7H14");
export const CalibrateIcon = icon(
  <>
    <circle cx="8" cy="8" r="4.6" />
    <circle cx="8" cy="8" r="1" fill="currentColor" stroke="none" />
    <path d="M8 1.5v3.2M8 11.3v3.2M1.5 8h3.2M11.3 8h3.2" />
  </>,
);

// Actions
export const PlusIcon = path("M8 3v10M3 8h10");
export const MinusIcon = path("M3 8h10");
export const CloseIcon = path("m4 4 8 8M12 4l-8 8");
export const CheckIcon = path("m3 8.6 3.2 3.2L13 4.8");
export const ChevronDownIcon = path("m4.5 6.3 3.5 3.5 3.5-3.5");
export const ChevronUpIcon = path("m4.5 9.7 3.5-3.5 3.5 3.5");
export const ChevronRightIcon = path("m6.3 4.5 3.5 3.5-3.5 3.5");
export const ChevronLeftIcon = path("M9.7 4.5 6.2 8l3.5 3.5");
export const ArrowUpIcon = path("M8 13V3.5M4 7.3l4-4 4 4");
export const ArrowDownIcon = path("M8 3v9.5M4 8.7l4 4 4-4");
export const ArrowRightIcon = path("M3 8h9.5M8.7 4l4 4-4 4");
export const SearchIcon = path("M7 11.7a4.7 4.7 0 1 0 0-9.4 4.7 4.7 0 0 0 0 9.4zM10.5 10.5l3.3 3.3");
export const FilterIcon = path("M2 3.5h12L9.5 8.8v4.4l-3-1.6V8.8z");
export const MoreIcon = solid("M3.5 9.3a1.3 1.3 0 1 0 0-2.6 1.3 1.3 0 0 0 0 2.6zM8 9.3a1.3 1.3 0 1 0 0-2.6 1.3 1.3 0 0 0 0 2.6zM12.5 9.3a1.3 1.3 0 1 0 0-2.6 1.3 1.3 0 0 0 0 2.6z");
export const GripIcon = solid("M6 4.7a1.1 1.1 0 1 0 0-2.2 1.1 1.1 0 0 0 0 2.2zM10 4.7a1.1 1.1 0 1 0 0-2.2 1.1 1.1 0 0 0 0 2.2zM6 9.1a1.1 1.1 0 1 0 0-2.2 1.1 1.1 0 0 0 0 2.2zM10 9.1a1.1 1.1 0 1 0 0-2.2 1.1 1.1 0 0 0 0 2.2zM6 13.5a1.1 1.1 0 1 0 0-2.2 1.1 1.1 0 0 0 0 2.2zM10 13.5a1.1 1.1 0 1 0 0-2.2 1.1 1.1 0 0 0 0 2.2z");
export const TrashIcon = path("M2.5 4.2h11M6 4.2V2.5h4v1.7M4 4.2l.6 9.3h6.8l.6-9.3M6.7 6.8v4.2M9.3 6.8v4.2");
export const CopyIcon = path("M5.5 5.5h8v8h-8zM10.5 5.5v-3h-8v8h3");
export const PencilIcon = path("m10.7 2.8 2.5 2.5-7.9 7.9-3 .5.5-3zM9.2 4.3l2.5 2.5");
export const UndoIcon = path("M5.5 3 2.5 6l3 3M2.5 6h7a4 4 0 0 1 0 8H6.5");
export const RedoIcon = path("m10.5 3 3 3-3 3M13.5 6h-7a4 4 0 0 0 0 8h3");
export const ResetIcon = path("M3 3v3.2h3.2M3.2 6.1A5.4 5.4 0 1 1 2.7 9");
export const RefreshIcon = path("M13.2 6.5A5.4 5.4 0 0 0 3.4 5.1M2.8 9.5a5.4 5.4 0 0 0 9.8 1.4M3.2 2.4v2.9h2.9M12.8 13.6v-2.9H9.9");
export const SaveIcon = path("M2.5 2.5h8.6l2.4 2.4v8.6h-11zM5 2.5v3.6h5V2.5M4.8 13.5V9.2h6.4v4.3");
export const DownloadIcon = path("M8 2.5v7.3M4.8 6.8 8 10l3.2-3.2M2.8 12.8h10.4");
export const UploadIcon = path("M8 10V2.8M4.8 5.8 8 2.6l3.2 3.2M2.8 12.8h10.4");
export const ExternalIcon = path("M6.5 3.5h-4v10h10v-4M9 2.5h4.5V7M13.2 2.8 7.3 8.7");
export const LinkIcon = path("M6.8 9.2a2.7 2.7 0 0 0 3.8 0l2.2-2.2a2.7 2.7 0 0 0-3.8-3.8L8.2 4M9.2 6.8a2.7 2.7 0 0 0-3.8 0L3.2 9A2.7 2.7 0 0 0 7 12.8l.8-.8");
export const PlayIcon = solid("M4.5 2.8v10.4a.6.6 0 0 0 .9.5l8.2-5.2a.6.6 0 0 0 0-1L5.4 2.3a.6.6 0 0 0-.9.5z");
export const PauseIcon = solid("M4 2.8h2.8v10.4H4zM9.2 2.8H12v10.4H9.2z");
export const StopIcon = solid("M4 3.4h8a.6.6 0 0 1 .6.6v8a.6.6 0 0 1-.6.6H4a.6.6 0 0 1-.6-.6V4a.6.6 0 0 1 .6-.6z");
export const ToStartIcon = path("M3.5 3v10M12.5 3.5v9L6 8z");
export const ToEndIcon = path("M12.5 3v10M3.5 3.5v9L10 8z");
export const LoopIcon = path("M3 7V6a2 2 0 0 1 2-2h7.5M10.5 2l2 2-2 2M13 9v1a2 2 0 0 1-2 2H3.5M5.5 14l-2-2 2-2");
export const SlidersIcon = path("M2.5 4.5h6M11.5 4.5h2M2.5 11.5h2M7.5 11.5h6M10 6.2a1.7 1.7 0 1 0 0-3.4 1.7 1.7 0 0 0 0 3.4zM6 13.2a1.7 1.7 0 1 0 0-3.4 1.7 1.7 0 0 0 0 3.4z");
export const CommandIcon = path("M5.8 5.8h4.4v4.4H5.8zM5.8 5.8H4.1a1.7 1.7 0 1 1 1.7-1.7zM10.2 5.8V4.1a1.7 1.7 0 1 1 1.7 1.7zM10.2 10.2h1.7a1.7 1.7 0 1 1-1.7 1.7zM5.8 10.2v1.7a1.7 1.7 0 1 1-1.7-1.7z");

// Status
export const InfoIcon = path("M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM8 7.3v3.5M8 5.1v.1");
export const WarningIcon = path("M8 2.3 14.3 13H1.7zM8 6.5v3.2M8 11.3v.1");
export const ErrorIcon = path("M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM6 6l4 4M10 6l-4 4");
export const SuccessIcon = path("M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM5.3 8.2l1.9 1.9 3.5-3.9");
export const ClockIcon = path("M8 14A6 6 0 1 0 8 2a6 6 0 0 0 0 12zM8 4.8V8l2.2 1.5");

// Views and data
export const EyeIcon = path("M1.5 8S4 3.8 8 3.8 14.5 8 14.5 8 12 12.2 8 12.2 1.5 8 1.5 8zM8 9.9a1.9 1.9 0 1 0 0-3.8 1.9 1.9 0 0 0 0 3.8z");
export const EyeOffIcon = path("M3.5 5.3C2.2 6.5 1.5 8 1.5 8S4 12.2 8 12.2c.9 0 1.7-.2 2.5-.5M6.3 4c.5-.1 1.1-.2 1.7-.2 4 0 6.5 4.2 6.5 4.2s-.6 1.1-1.7 2.2M2.5 2.5l11 11M6.7 6.6a1.9 1.9 0 0 0 2.7 2.7");
export const LockIcon = path("M3.8 7.2h8.4v6.3H3.8zM5.6 7.2V5a2.4 2.4 0 0 1 4.8 0v2.2");
export const UnlockIcon = path("M3.8 7.2h8.4v6.3H3.8zM5.6 7.2V4.6a2.4 2.4 0 0 1 4.6-.9");
export const XRayIcon = path("M5 2.5h6v11H5zM5 5.5h6M8 7.3v4.4M6.6 8.6 8 7.3l1.4 1.3");
export const CameraIcon = path("M2 4.8h2.8L6 3h4l1.2 1.8H14v8.2H2zM8 11.1a2.4 2.4 0 1 0 0-4.8 2.4 2.4 0 0 0 0 4.8z");
export const FitIcon = path("M2.5 5.5v-3h3M10.5 2.5h3v3M13.5 10.5v3h-3M5.5 13.5h-3v-3M5.5 5.5h5v5h-5z");
export const FullscreenIcon = path("M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10");
export const TableIcon = path("M2.5 3h11v10h-11zM2.5 6.3h11M2.5 9.6h11M6.5 3v10");
export const ChartIcon = path("M2.5 2.5v11h11M4.8 10.2l2.6-3.4 2.2 1.8 3.4-4.4");
export const CompareIcon = path("M2.5 2.5v11h11M4.8 10.8c2-.4 3-4 7.7-4.3M4.8 7.6c2.4-.2 3.4-3 7.7-3.6");
export const FileIcon = path("M4 1.8h5L12.5 5.3v8.9H4zM9 1.8v3.5h3.5");
export const FolderIcon = path("M1.8 3.5h4.4l1.5 1.8h6.5v7.4H1.8z");
export const FlameIcon = path("M8.3 1.5c.5 2.6 3.9 4.2 3.9 7.8A4.2 4.2 0 0 1 8 13.9a4.2 4.2 0 0 1-4.2-4.4c0-1.7.9-2.9 1.9-3.9.1 1.1.5 1.8 1.2 2.2C6.7 5.6 6.9 3.2 8.3 1.5z");

// Rocket parts, for component lists
export const StageIcon = path("M5.5 5.5h5v8h-5zM5.5 5.5C5.5 3.7 6.5 2.5 8 1.8c1.5.7 2.5 1.9 2.5 3.7M5.5 10h5");
export const NoseConeIcon = path("M8 2c2.6 2.8 3.7 6 3.7 11.5H4.3C4.3 8 5.4 4.8 8 2z");
export const TubeIcon = path("M5 2.5h6v11H5zM5 5h6");
export const TransitionIcon = path("M6 2.5h4l2 11H4z");
export const FinIcon = path("M4.5 2.5h1.8v11H4.5zM6.3 5.5l5.7 5v3H6.3z");
export const RingIcon = path("M8 13.5a5.5 5.5 0 1 0 0-11 5.5 5.5 0 0 0 0 11zM8 10.3a2.3 2.3 0 1 0 0-4.6 2.3 2.3 0 0 0 0 4.6z");
export const MassIcon = path("M6 5.3a2 2 0 1 1 4 0M4.3 5.3h7.4l1.3 8.2H3z");
export const ParachuteIcon = path("M2 7.3a6 5 0 0 1 12 0zM2 7.3l6 6.7 6-6.7M6 7.3 8 14l2-6.7");
export const MotorIcon = path("M5.5 1.8h5v7.7h-5zM6.5 9.5 5.2 12h5.6L9.5 9.5M8 13.3v1.2M6.3 13.3l-.3.7M9.7 13.3l.3.7");
export const LugIcon = path("M3.5 1.5v13M6.5 5h3.2a1.5 1.5 0 0 1 0 6H6.5zM3.5 6.5h3M3.5 9.5h3");
export const CouplerIcon = path("M3 2.5h10v11H3zM6 2.5v11M10 2.5v11");
export const StreamerIcon = path("M3 2v12M3 3.4c2.6-1.4 4.1 1.4 6.6.2 1.3-.7 2.4-.6 3.4 0v4.2c-1-.6-2.1-.7-3.4 0C7.1 9 5.6 6.2 3 7.6");
export const BatteryIcon = path("M2 5h10.3v6H2zM12.3 7H14v2h-1.7M4.6 7.2v1.6M7.1 7.2v1.6M9.6 7.2v1.6");
export const GimbalIcon = path("M8 13.6A5.6 5.6 0 1 0 8 2.4a5.6 5.6 0 0 0 0 11.2zM7.4 4.6l3 1.1-1.8 5-3-1.1zM.9 8h1.5M13.6 8h1.5");
export const CubeIcon = path("M8 1.8 13.4 5v6L8 14.2 2.6 11V5zM2.6 5 8 8.2 13.4 5M8 8.2v6");
export const AvionicsIcon = path("M3 4h10v8H3zM5.3 6.3h2.4v2.4H5.3zM9.8 6.5h1.2M9.8 8.5h1.2M5.3 10.3H11");
