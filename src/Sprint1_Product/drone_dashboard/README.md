# Drone Dashboard

A Vite-based dashboard for monitoring and controlling drones via a Raspberry Pi server.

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

### 2. Vite Dashboard Setup

On your development machine, in the main project directory:

```bash
# Install dependencies (first time only)
npm install

# Start the development server
npm run dev
```

The Vite dashboard will be available at the URL shown in the terminal `http:localhost:8080`.
# Get the IP from the Raspberry Pi

On the PI, open the terminal and type the command 
```bash
hostname -I
#This will output the IP of the Pi, this must be done after create_ap.py has ran
```
Next, navigate to src\components\drone\CameraFeed.tsx and make the following modification
```
const VIDEO_URL = "{YOUR PI IP HERE}:8000/video";
```
Once everything is running and the frontend device is connected to the PI, the live video feed will automatically show up


## Project Structure

- `python_server/` - Raspberry Pi server scripts
  - `create_ap.py` - Access point setup
  - `server.py` - Main server application
- `src/` - Vite application source code
  - `components/drone/` - Drone-specific UI components
  - `pages/` - Application pages

## Usage

1. Ensure the Raspberry Pi server is running and accessible
2. Connect to the Raspberry Pi wifi named "Pi-Drone" on a seperate computer
3. Start the Vite development server
4. Open the dashboard in your browser
5. Monitor drone status, GPS data, and camera feed through the interface as long a webcam is plugged into the Raspberry Pi.
