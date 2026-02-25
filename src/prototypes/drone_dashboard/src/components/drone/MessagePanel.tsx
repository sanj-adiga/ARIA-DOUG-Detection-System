import React, { useState, useRef, useEffect } from 'react';
import HudPanel from './HudPanel';
import { Send, MessageSquare, ChevronRight } from 'lucide-react';
import { cn } from '@/lib/utils';

interface Message {
  id: string;
  text: string;
  timestamp: Date;
  type: 'sent' | 'received' | 'system';
}

interface MessagePanelProps {
  messages: Message[];
  onSendMessage: (text: string) => void;
  isConnected: boolean;
}

const MessagePanel: React.FC<MessagePanelProps> = ({ 
  messages, 
  onSendMessage,
  isConnected 
}) => {
  const [inputText, setInputText] = useState('');
  const messagesEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = () => {
    if (inputText.trim() && isConnected) {
      onSendMessage(inputText.trim());
      setInputText('');
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <HudPanel title="Communications" className="h-full flex flex-col">
      {/* Messages container */}
      <div className="flex-1 min-h-[200px] max-h-[300px] overflow-y-auto space-y-2 mb-4 scrollbar-thin">
        {messages.length === 0 ? (
          <div className="text-center py-8 text-muted-foreground">
            <MessageSquare className="w-8 h-8 mx-auto mb-2 opacity-50" />
            <p className="text-sm">No messages</p>
            <p className="text-xs mt-1">Start communication...</p>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={cn(
                "p-2 rounded text-sm",
                msg.type === 'sent' && "bg-primary/20 border border-primary/30 ml-4",
                msg.type === 'received' && "bg-secondary border border-secondary mr-4",
                msg.type === 'system' && "bg-warning/10 border border-warning/30 text-warning text-center text-xs"
              )}
            >
              {msg.type !== 'system' && (
                <div className="flex items-center gap-2 mb-1">
                  <ChevronRight className={cn(
                    "w-3 h-3",
                    msg.type === 'sent' ? "text-primary" : "text-success"
                  )} />
                  <span className={cn(
                    "text-[10px] uppercase tracking-wider",
                    msg.type === 'sent' ? "text-primary" : "text-success"
                  )}>
                    {msg.type === 'sent' ? 'Outgoing' : 'Incoming'}
                  </span>
                  <span className="text-[10px] text-muted-foreground ml-auto">
                    {msg.timestamp.toLocaleTimeString('en-US', { hour12: false })}
                  </span>
                </div>
              )}
              <p className={cn(
                msg.type === 'system' ? "text-warning" : "text-foreground/90"
              )}>
                {msg.text}
              </p>
            </div>
          ))
        )}
        <div ref={messagesEndRef} />
      </div>

      {/* Input area */}
      <div className="flex gap-2">
        <div className="flex-1 relative">
          <input
            type="text"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={isConnected ? "Type message..." : "Disconnected"}
            disabled={!isConnected}
            className={cn(
              "w-full px-4 py-2 bg-input border border-primary/30 rounded",
              "text-sm text-foreground placeholder:text-muted-foreground",
              "focus:outline-none focus:border-primary focus:ring-1 focus:ring-primary/50",
              "disabled:opacity-50 disabled:cursor-not-allowed",
              "transition-colors"
            )}
          />
        </div>
        <button
          onClick={handleSend}
          disabled={!inputText.trim() || !isConnected}
          className={cn(
            "px-4 py-2 rounded font-display text-sm uppercase tracking-wider",
            "bg-primary text-primary-foreground",
            "hover:bg-primary/90 disabled:opacity-50 disabled:cursor-not-allowed",
            "transition-all glow-primary",
            "flex items-center gap-2"
          )}
        >
          <Send className="w-4 h-4" />
          <span className="hidden sm:inline">Send</span>
        </button>
      </div>
    </HudPanel>
  );
};

export default MessagePanel;
