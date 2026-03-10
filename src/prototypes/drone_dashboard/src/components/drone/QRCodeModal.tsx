import React, { useState } from 'react';
import * as QRCodeReact from 'qrcode.react';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Button } from '@/components/ui/button';
import { Copy, Download, X, Plus, Trash2 } from 'lucide-react';
import { toast } from 'sonner';

interface QRCodeModalProps {
  isOpen: boolean;
  onClose: () => void;
  latitude: number;
  longitude: number;
  altitude?: number;
  alertMessage?: string;
}

const QRCodeModal: React.FC<QRCodeModalProps> = ({
  isOpen,
  onClose,
  latitude,
  longitude,
  altitude,
  alertMessage,
}) => {
  const [phoneNumber, setPhoneNumber] = useState('');
  const [savedNumbers, setSavedNumbers] = useState<{ label: string; number: string }[]>([]);
  const [newLabel, setNewLabel] = useState('');
  const [newNumber, setNewNumber] = useState('');

  // Build message content
  const mapsUrl = `https://maps.google.com/?q=${latitude},${longitude}`;
  const lines = [
    alertMessage || 'ALERT: Person detected - requesting assistance',
    `Pin: ${latitude.toFixed(6)}, ${longitude.toFixed(6)}`,
    ...(altitude !== undefined ? [`Altitude: ${altitude.toFixed(1)}m`] : []),
    mapsUrl,
  ];
  const body = lines.join('\n');

  // Strip non-digit characters (except leading +) for the SMS URI
  const cleanNumber = phoneNumber.replace(/(?!^\+)\D/g, '');

  // SMSTO QR format: SMSTO:<number>:<message>
  // Standard QR SMS format recognized by both iPhone and Android.
  // Falls back to Google Maps URL if no number is entered.
  const qrValue = cleanNumber
    ? `SMSTO:${cleanNumber}:${body}`
    : mapsUrl;

  const handleAddNumber = () => {
    const cleaned = newNumber.replace(/(?!^\+)\D/g, '');
    if (!cleaned) {
      toast.error('Enter a valid phone number');
      return;
    }
    const label = newLabel.trim() || cleaned;
    setSavedNumbers((prev) => [...prev, { label, number: cleaned }]);
    setNewLabel('');
    setNewNumber('');
    toast.success(`Added ${label}`);
  };

  const handleRemoveNumber = (index: number) => {
    setSavedNumbers((prev) => prev.filter((_, i) => i !== index));
  };

  const handleSelectNumber = (number: string) => {
    setPhoneNumber(number);
  };

  const handleCopyCoordinates = () => {
    navigator.clipboard.writeText(body);
    toast.success('Alert details copied to clipboard');
  };

  const handleDownloadQR = () => {
    const qrElement = document.getElementById('qr-code');
    if (qrElement) {
      const canvas = qrElement.querySelector('canvas');
      if (canvas) {
        const link = document.createElement('a');
        link.href = canvas.toDataURL('image/png');
        link.download = `alert-${latitude.toFixed(2)}-${longitude.toFixed(2)}.png`;
        link.click();
        toast.success('QR code downloaded');
      }
    }
  };

  return (
    <Dialog open={isOpen} onOpenChange={onClose}>
      <DialogContent className="!max-w-none" style={{ width: '750px' }}>
        <DialogHeader>
          <DialogTitle>Share Alert via QR Code</DialogTitle>
          <DialogDescription>
            Select a saved number or enter one manually. Leave blank for a Maps link.
          </DialogDescription>
        </DialogHeader>

        <div className="flex gap-6">
          {/* Left column: contacts & inputs */}
          <div className="flex flex-col gap-3 flex-1 min-w-0">
            {/* Saved Numbers */}
            <div>
              <p className="text-xs font-display text-primary mb-2">SAVED NUMBERS</p>
              {savedNumbers.length === 0 ? (
                <p className="text-xs text-muted-foreground mb-2">No saved numbers. Add one below.</p>
              ) : (
                <div className="flex flex-col gap-1 mb-2">
                  {savedNumbers.map((entry, i) => (
                    <div
                      key={i}
                      className={`flex items-center justify-between px-3 py-1.5 rounded border text-sm cursor-pointer transition-colors ${
                        phoneNumber === entry.number
                          ? 'border-primary bg-primary/10 text-primary'
                          : 'border-primary/20 bg-secondary/30 text-foreground hover:bg-secondary/50'
                      }`}
                      onClick={() => handleSelectNumber(entry.number)}
                    >
                      <span className="truncate">
                        <span className="font-medium">{entry.label}</span>
                        {entry.label !== entry.number && (
                          <span className="text-muted-foreground ml-2">{entry.number}</span>
                        )}
                      </span>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleRemoveNumber(i);
                        }}
                        className="ml-2 text-muted-foreground hover:text-destructive shrink-0"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {/* Add new number */}
              <div className="flex gap-2">
                <input
                  type="text"
                  placeholder="Label (optional)"
                  value={newLabel}
                  onChange={(e) => setNewLabel(e.target.value)}
                  className="flex-1 min-w-0 px-2 py-1.5 text-sm rounded border border-primary/20 bg-secondary/30 text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
                />
                <input
                  type="tel"
                  placeholder="+1 555 123 4567"
                  value={newNumber}
                  onChange={(e) => setNewNumber(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleAddNumber()}
                  className="flex-1 min-w-0 px-2 py-1.5 text-sm rounded border border-primary/20 bg-secondary/30 text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
                />
                <Button onClick={handleAddNumber} variant="outline" size="sm" className="shrink-0">
                  <Plus className="w-4 h-4" />
                </Button>
              </div>
            </div>

            {/* Active number input */}
            <div>
              <label htmlFor="phone-input" className="text-xs font-display text-primary mb-1 block">
                RECIPIENT
              </label>
              <input
                id="phone-input"
                type="tel"
                placeholder="+1 555 123 4567"
                value={phoneNumber}
                onChange={(e) => setPhoneNumber(e.target.value)}
                className="w-full px-3 py-2 text-sm rounded border border-primary/20 bg-secondary/30 text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
              />
              <p className="text-xs text-muted-foreground mt-1">
                {cleanNumber ? 'QR will open Messages with this recipient' : 'QR will open Google Maps location'}
              </p>
            </div>

            {/* Message Preview */}
            <div className="p-3 bg-secondary/30 rounded border border-primary/20">
              <p className="text-xs font-display text-primary mb-1">MESSAGE PREVIEW</p>
              <p className="text-sm text-foreground/80 font-mono break-all whitespace-pre-line">
                {body}
              </p>
            </div>

            {/* Action Buttons */}
            <div className="flex gap-2">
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
          </div>

          {/* Right column: QR code */}
          <div className="flex flex-col items-center justify-center shrink-0">
            <div
              id="qr-code"
              className="p-3 bg-white rounded-lg border border-primary/20"
            >
              <QRCodeReact.QRCodeSVG
                value={qrValue}
                size={180}
                level="M"
                includeMargin={true}
                fgColor="#000000"
                bgColor="#ffffff"
              />
            </div>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default QRCodeModal;
