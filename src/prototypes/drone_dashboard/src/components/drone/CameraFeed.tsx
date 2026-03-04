import React, { useEffect, useRef, useState } from "react";

type Props = {
  className?: string;
  mode?: "raw" | "boxes";
};

// Both are direct MJPEG multipart streams — use <img> for both.
// Trailing slash avoids Flask 308 redirects.
const RAW_URL = "http://10.42.0.83:8890/cam/";
const BOX_URL = "http://10.42.0.83:8890/cam_boxes/";

const CameraFeed: React.FC<Props> = React.memo(
  ({ className, mode = "raw" }) => {
    // Bump mountKey every time mode changes so React fully unmounts/remounts
    // the <img>, which forces the browser to open a fresh MJPEG connection.
    const [mountKey, setMountKey] = useState(0);
    const prevMode = useRef(mode);

    useEffect(() => {
      if (prevMode.current !== mode) {
        prevMode.current = mode;
        setMountKey((k) => k + 1);
      }
    }, [mode]);

    const src = mode === "boxes" ? BOX_URL : RAW_URL;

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
        {/* <img> handles multipart/x-mixed-replace natively for both streams.
            The key forces a full remount (= fresh HTTP connection) on every toggle. */}
        <img
          key={`${mode}-${mountKey}`}
          src={src}
          alt={mode === "boxes" ? "Camera (ML)" : "Camera (Raw)"}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            objectFit: "cover",
            display: "block",
          }}
        />
      </div>
    );
  },
);

export default CameraFeed;
