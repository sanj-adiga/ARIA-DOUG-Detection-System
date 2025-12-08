# Drone Dashboard

A React-based dashboard for monitoring and controlling drones via a Raspberry Pi server.

## Prerequisites

- **Raspberry Pi**: Python 3.x installed
- **Development Machine**: Node.js and npm installed

## Setup and Running

### 1. Raspberry Pi Server Setup

On your Raspberry Pi, navigate to the `python_server` directory and run the following scripts. You only need to put the two python scripts from the `python_server` directory onto the Pi:

```bash
# Run the wifi access point creation script
python create_ap.py

# Run the server
python server.py
```

The Python server will handle drone communication and serve data to the dashboard.

### 2. React Dashboard Setup

On your development machine, in the main project directory:

```bash
# Install dependencies (first time only)
npm install

# Start the development server
npm run dev
```

The React dashboard will be available at the URL shown in the terminal `http:localhost:8080`.

## Project Structure

- `python_server/` - Raspberry Pi server scripts
  - `create_ap.py` - Access point setup
  - `server.py` - Main server application
- `src/` - React application source code
  - `components/drone/` - Drone-specific UI components
  - `pages/` - Application pages

## Usage

1. Ensure the Raspberry Pi server is running and accessible
2. Connect to the Raspberry Pi wifi named "Pi-Drone" on a seperate computer
3. Start the React development server
4. Open the dashboard in your browser
5. Monitor drone status, GPS data, and camera feed through the interface as long a webcam is plugged into the Raspberry Pi.
