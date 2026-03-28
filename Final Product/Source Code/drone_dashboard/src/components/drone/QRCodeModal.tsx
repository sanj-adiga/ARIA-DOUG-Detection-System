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
import { Copy, Download, X, Plus, Trash2, RotateCcw } from 'lucide-react';
import { toast } from 'sonner';

export interface Contact {
  id: string;
  label: string;
  number: string;
}

interface QRCodeModalProps {
  isOpen: boolean;
  onClose: () => void;
  latitude: number;
  longitude: number;
  altitude?: number;
  alertMessage?: string;
  // Shared contact book
  contacts: Contact[];
  onAddContact: (contact: Contact) => void;
  onRemoveContact: (id: string) => void;
}

const QRCodeModal: React.FC<QRCodeModalProps> = ({
  isOpen,
  onClose,
  latitude,
  longitude,
  altitude,
  alertMessage,
  contacts,
  onAddContact,
  onRemoveContact,
}) => {
  const [phoneNumber, setPhoneNumber] = useState('');
  const [newLabel, setNewLabel] = useState('');
  const [newNumber, setNewNumber] = useState('');

  // Default message components
  const mapsUrl = `https://maps.google.com/?q=${latitude},${longitude}`;
  const defaultAlertLine = alertMessage || 'ALERT: Person detected - requesting assistance';
  const defaultCoordLine = `Pin: ${latitude.toFixed(6)}, ${longitude.toFixed(6)}`;
  const defaultAltLine = altitude !== undefined ? `Altitude: ${altitude.toFixed(1)}m` : '';
  const defaultMessageLines = [
    defaultAlertLine,
    defaultCoordLine,
    ...(defaultAltLine ? [defaultAltLine] : []),
    mapsUrl,
  ];
  const defaultMessageText = defaultMessageLines.join('\n');

  const [editableMessage, setEditableMessage] = useState(defaultMessageText);

  // Reset message when modal opens with new alert
  React.useEffect(() => {
    if (isOpen) setEditableMessage(defaultMessageText);
  }, [isOpen, latitude, longitude, alertMessage]);

  const handleResetMessage = () => {
    setEditableMessage(defaultMessageText);
    toast.success('Message reset to default');
  };

  const cleanNumber = phoneNumber.replace(/(?!^\+)\D/g, '');
  const qrValue = cleanNumber ? `SMSTO:${cleanNumber}:${editableMessage}` : mapsUrl;

  const handleAddContact = () => {
    const cleaned = newNumber.replace(/(?!^\+)\D/g, '');
    if (!cleaned) {
      toast.error('Enter a valid phone number');
      return;
    }
    const label = newLabel.trim() || cleaned;
    onAddContact({
      id: `c-${Date.now()}-${Math.random().toString(16).slice(2)}`,
      label,
      number: cleaned,
    });
    setNewLabel('');
    setNewNumber('');
    toast.success(`Saved ${label} to contacts`);
  };

  const handleSelectContact = (number: string) => {
    setPhoneNumber((prev) => (prev === number ? '' : number));
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(editableMessage);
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
      <DialogContent className="!max-w-none" style={{ width: '780px' }}>
        <DialogHeader>
          <DialogTitle>Share Alert via QR Code</DialogTitle>
          <DialogDescription>
            Select a saved contact or enter a number manually. Leave blank for a Maps link.
          </DialogDescription>
        </DialogHeader>

        <div className="flex gap-6">
          {/* Left column */}
          <div className="flex flex-col gap-3 flex-1 min-w-0">

            {/* Contact Book */}
            <div>
              <p className="text-xs font-display text-primary mb-2">CONTACT BOOK</p>
              {contacts.length === 0 ? (
                <p className="text-xs text-muted-foreground mb-2">No saved contacts yet. Add one below.</p>
              ) : (
                <div className="flex flex-col gap-1 mb-2 max-h-[130px] overflow-y-auto pr-1">
                  {contacts.map((c) => (
                    <div
                      key={c.id}
                      className={`flex items-center justify-between px-3 py-1.5 rounded border text-sm cursor-pointer transition-colors ${
                        phoneNumber === c.number
                          ? 'border-primary bg-primary/10 text-primary'
                          : 'border-primary/20 bg-secondary/30 text-foreground hover:bg-secondary/50'
                      }`}
                      onClick={() => handleSelectContact(c.number)}
                    >
                      <span className="truncate">
                        <span className="font-medium">{c.label}</span>
                        {c.label !== c.number && (
                          <span className="text-muted-foreground ml-2 text-xs">{c.number}</span>
                        )}
                      </span>
                      <div className="flex items-center gap-1 shrink-0 ml-2">
                        {phoneNumber === c.number && (
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-primary/20 text-primary border border-primary/30 select-none">
                            selected
                          </span>
                        )}
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            if (phoneNumber === c.number) setPhoneNumber('');
                            onRemoveContact(c.id);
                          }}
                          className="p-0.5 text-muted-foreground hover:text-destructive"
                          title="Remove contact"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* Add new contact */}
              <div className="flex gap-2">
                <input
                  type="text"
                  placeholder="Contact Name"
                  value={newLabel}
                  onChange={(e) => setNewLabel(e.target.value)}
                  className="flex-1 min-w-0 px-2 py-1.5 text-sm rounded border border-primary/20 bg-secondary/30 text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
                />
                <input
                  type="tel"
                  placeholder="+1 555 123 4567"
                  value={newNumber}
                  onChange={(e) => setNewNumber(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleAddContact()}
                  className="flex-1 min-w-0 px-2 py-1.5 text-sm rounded border border-primary/20 bg-secondary/30 text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
                />
                <Button onClick={handleAddContact} variant="outline" size="sm" className="shrink-0">
                  <Plus className="w-4 h-4" />
                </Button>
              </div>
            </div>

            {/* Recipient */}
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

            {/* Editable Message */}
            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-xs font-display text-primary">MESSAGE</label>
                <button
                  onClick={handleResetMessage}
                  className="flex items-center gap-1 text-[10px] text-muted-foreground hover:text-primary transition-colors"
                  title="Reset to default"
                >
                  <RotateCcw className="w-3 h-3" />
                  Reset
                </button>
              </div>
              <textarea
                value={editableMessage}
                onChange={(e) => setEditableMessage(e.target.value)}
                rows={5}
                className="w-full px-3 py-2 text-sm font-mono rounded border border-primary/20 bg-secondary/30 text-foreground/80 placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary resize-none"
              />
            </div>

            {/* Actions */}
            <div className="flex gap-2">
              <Button onClick={handleCopy} variant="outline" size="sm" className="flex-1">
                <Copy className="w-4 h-4 mr-2" />
                Copy
              </Button>
              <Button onClick={handleDownloadQR} variant="outline" size="sm" className="flex-1">
                <Download className="w-4 h-4 mr-2" />
                Download
              </Button>
              <Button onClick={onClose} variant="outline" size="sm" className="flex-1">
                <X className="w-4 h-4 mr-2" />
                Close
              </Button>
            </div>
          </div>

          {/* QR Code */}
          <div className="flex flex-col items-center justify-center shrink-0">
            <div id="qr-code" className="p-3 bg-white rounded-lg border border-primary/20">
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
