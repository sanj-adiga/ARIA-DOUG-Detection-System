import DroneInterface from '@/components/drone/DroneInterface';
import { Helmet } from 'react-helmet-async';

const Index = () => {
  return (
    <>
      <Helmet>
        <title>Drone Control System | Tactical Monitoring Interface</title>
        <meta name="description" content="Advanced drone control interface with live camera feed, GPS tracking, compass navigation, and secure communications." />
      </Helmet>
      <DroneInterface />
    </>
  );
};

export default Index;
