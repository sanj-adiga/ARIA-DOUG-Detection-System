import React from "react";

type Props = {
  className?: string;
  mode?: "raw" | "boxes";
};

// Use direct MJPEG endpoints (NOT the *_page endpoints)
const RAW_STREAM = "http://10.0.0.191:8890/cam";
// Change this to your actual boxes STREAM endpoint if it exists (often /cam_boxes)
const BOX_STREAM = "http://10.0.0.191:8890/cam_boxes";

const CameraFeed: React.FC<Props> = React.memo(({ className = "", mode = "raw" }) => {
  const src = React.useMemo(() => {
    const base = mode === "boxes" ? BOX_STREAM : RAW_STREAM;
    // cache buster
    return `${base}?t=${Date.now()}`;
  }, [mode]);

  return (
    <div className={className} style={{ width: "100%", height: "100%", overflow: "hidden", background: "rgba(10, 15, 25, 0.55)" }}>
      <img
        src={src}
        alt={mode === "boxes" ? "Camera (ML)" : "Camera"}
        style={{
          width: "100%",
          height: "100%",
          objectFit: "contain", // use "cover" if you prefer filling the box (cropping edges)
          display: "block",
        }}
      />
    </div>
  );
});

export default CameraFeed;
