import React from "react";

type Props = {
  className?: string;
  mode?: "raw" | "boxes";
};

const RAW_URL = "http://10.42.0.1:8889/cam";
const BOX_URL = "http://10.42.0.134:8890/cam_boxes_page";

const CameraFeed: React.FC<Props> = React.memo(
  ({ className, mode = "raw" }) => {
    const src = React.useMemo(() => {
      const base = mode === "boxes" ? BOX_URL : RAW_URL;
      return `${base}?t=${Date.now()}`;
    }, [mode]);

    return (
      <div
        className={className}
        style={{
          position: "relative",
          width: "100%",
          height: "100%",
          overflow: "hidden",
          background: "#000",
        }}
      >
        <iframe
          key={mode}
          title={mode === "boxes" ? "Camera (ML)" : "Camera"}
          src={src}
          allow="autoplay; fullscreen"
          sandbox="allow-same-origin allow-scripts allow-forms allow-popups"
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            border: 0,
            display: "block",
          }}
        />
      </div>
    );
  },
);

export default CameraFeed;
