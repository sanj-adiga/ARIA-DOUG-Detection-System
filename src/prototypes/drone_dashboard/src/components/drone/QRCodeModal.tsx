import React from 'react';
import * as QRCodeReact from 'qrcode.react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Copy, Download, X } from 'lucide-react';
import { toast } from 'sonner';

interface QRCodeModalProps {
  isOpen: boolean;
  onClose: () => void;
  latitude: number;
  longitude: number;
  altitude?: number;
}

const QRCodeModal: React.FC<QRCodeModalProps> = ({
  isOpen,
  onClose,
  latitude,
  longitude,
  altitude,
}) => {
  // Format coordinates for the QR code content
  // Using Google Maps URL format which works across all platforms
  const mapsUrl = `https://maps.google.com/?q=${latitude},${longitude}`;

  // Also create an SMS-friendly format for direct messaging
  const smsText = `Location: ${latitude.toFixed(6)}, ${longitude.toFixed(6)}${
    altitude ? ` (Alt: ${altitude.toFixed(1)}m)` : ''
  }`;

  const handleCopyCoordinates = () => {
    navigator.clipboard.writeText(smsText);
    toast.success('Coordinates copied to clipboard');
  };

  const handleDownloadQR = () => {
    const qrElement = document.getElementById('qr-code');
    if (qrElement) {
      const canvas = qrElement.querySelector('canvas');
      if (canvas) {
        const link = document.createElement('a');
        link.href = canvas.toDataURL('image/png');
        link.download = `location-${latitude.toFixed(2)}-${longitude.toFixed(2)}.png`;
        link.click();
        toast.success('QR code downloaded');
      }
    }
  };

  return (
    <Dialog open={isOpen} onOpenChange={onClose}>
      <DialogContent className="max-w-sm">
        <DialogHeader>
          <DialogTitle>Share Location via QR Code</DialogTitle>
          <DialogDescription>
            Scan this QR code with your phone to share the location
          </DialogDescription>
        </DialogHeader>

        <div className="flex flex-col items-center gap-4">
          {/* QR Code */}
          <div
            id="qr-code"
            className="p-4 bg-white rounded-lg border border-primary/20"
          >
            <QRCodeReact.QRCodeSVG
              value={mapsUrl}
              size={256}
              level="H"
              includeMargin={true}
              fgColor="#000000"
              bgColor="#ffffff"
            />
          </div>

          {/* Coordinates Display */}
          <div className="w-full p-3 bg-secondary/30 rounded border border-primary/20">
            <p className="text-xs font-display text-primary mb-1">COORDINATES</p>
            <p className="text-sm text-foreground/80 font-mono break-all">
              {latitude.toFixed(6)}, {longitude.toFixed(6)}
            </p>
            {altitude !== undefined && (
              <p className="text-xs text-foreground/60 mt-1">
                Altitude: {altitude.toFixed(1)}m
              </p>
            )}
          </div>

          {/* Action Buttons */}
          <div className="w-full flex gap-2">
            <Button
              onClick={handleCopyCoordinates}
              variant="outline"
              size="sm"
              className="flex-1"
            >
              <Copy className="w-4 h-4 mr-2" />
              Copy
            </Button>
            <Button
              onClick={handleDownloadQR}
              variant="outline"
              size="sm"
              className="flex-1"
            >
              <Download className="w-4 h-4 mr-2" />
              Download
            </Button>
            <Button
              onClick={onClose}
              variant="outline"
              size="sm"
              className="flex-1"
            >
              <X className="w-4 h-4 mr-2" />
              Close
            </Button>
          </div>

          <p className="text-xs text-muted-foreground text-center">
            Scanning the QR code will open the location in Google Maps. You can then manually share the coordinates via messages.
          </p>
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default QRCodeModal;
