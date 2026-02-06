import React from "react";

type Props = {
  className?: string;
};

const CAMERA_URL = "http://10.42.0.1:8889/cam";

// React.memo prevents rerenders from causing iframe reloads
const CameraFeed: React.FC<Props> = React.memo(({ className }) => {
  return (
    <div className={className} style={{ pointerEvents: "none" }}>
      <iframe
        title="Camera"
        src={CAMERA_URL}
        allow="autoplay; fullscreen"
        // Allow the page to run its JS + keep same-origin so WebRTC works inside it
        sandbox="allow-same-origin allow-scripts allow-forms allow-popups"
        style={{
          width: "100%",
          height: "100%",
          border: 0,
          display: "block",
        }}
      />
    </div>
  );
});

export default CameraFeed;
