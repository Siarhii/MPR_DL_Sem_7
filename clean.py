"""
WhatsApp Chat Cleaner for LLM Fine-tuning - IMPROVED
Extracts YOUR messages only, creates proper conversation turns
BETTER filtering to prevent overfitting
"""

import re
import json
from pathlib import Path
from collections import defaultdict
from datetime import datetime

class WhatsAppCleaner:
    def __init__(self, your_name="Sarthak"):
        """
        Initialize cleaner
        
        Args:
            your_name: Your name as it appears in WhatsApp exports
        """
        self.your_name = your_name
        self.stats = {
            'total_messages': 0,
            'your_messages': 0,
            'conversations_created': 0,
            'filtered_out': 0
        }
    
    def parse_whatsapp_line(self, line):
        """
        Parse a single WhatsApp line
        Returns: (timestamp, sender, message) or None if system message
        """
        # Pattern: DD/MM/YY, HH:MM - Sender: Message
        pattern = r'(\d{2}/\d{2}/\d{2}), (\d{2}:\d{2}) - ([^:]+): (.+)'
        match = re.match(pattern, line)
        
        if not match:
            return None
        
        date, time, sender, message = match.groups()
        
        # Filter out system messages - EXPANDED LIST
        system_keywords = [
            'Messages and calls are end-to-end encrypted',
            'changed their phone number',
            'Missed voice call',
            '<Media omitted>',
            'This message was deleted',
            'You deleted this message',
            'created group',
            'added',
            'left',
            'changed the subject',
            'You\'re currently chatting',
            'changed this group\'s icon',
            'changed to',
            'security code changed',
        ]
        
        if any(keyword in message for keyword in system_keywords):
            return None
        
        return {
            'timestamp': f"{date} {time}",
            'sender': sender.strip(),
            'message': message.strip()
        }
    
    def parse_chat_file(self, filepath):
        """Parse entire WhatsApp chat export file"""
        messages = []
        
        with open(filepath, 'r', encoding='utf-8') as f:
            current_message = None
            
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parsed = self.parse_whatsapp_line(line)
                
                if parsed:
                    # New message
                    if current_message:
                        messages.append(current_message)
                    current_message = parsed
                else:
                    # Continuation of previous message (multiline)
                    if current_message:
                        current_message['message'] += ' ' + line
            
            # Add last message
            if current_message:
                messages.append(current_message)
        
        self.stats['total_messages'] += len(messages)
        return messages
    
    def is_valid_message(self, message):
        """Check if message is valid for training"""
        # Remove if too short
        if len(message) < 3:
            return False
        
        # Remove if just punctuation/emoji spam
        if re.match(r'^[.,!?😂😭🤣💀\s]+$', message):
            return False
        
        # Remove if just a link
        if message == '[link]':
            return False
        
        # Remove if just repeated characters
        if re.match(r'^(.)\1{4,}$', message):  # e.g., "lolololol"
            return False
        
        # Remove very short repeated words
        if message.lower() in ['yo yo', 'lol lol', 'bruh bruh', 'yeah yeah']:
            return False
        
        return True
    
    def clean_message_content(self, message):
        """Clean individual message content - IMPROVED"""
        # FIRST: Check for system messages that slipped through
        system_patterns = [
            r'You deleted this message',
            r'\d{2}/\d{2}/\d{2}, \d{2}:\d{2} -',  # Timestamp pattern
            r'<Media omitted>',
            r'This message was deleted',
        ]
        for pattern in system_patterns:
            if re.search(pattern, message):
                return None
        
        # Remove @mentions completely with proper spacing
        message = re.sub(r'@⁨[^⁩]+⁩\s*', '', message)
        message = re.sub(r'@\w+\s*', '', message)
        
        # Replace URLs with [link] only if there's other content
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        if re.search(url_pattern, message):
            other_content = re.sub(url_pattern, '', message).strip()
            if len(other_content) > 10:  # Only keep if substantial other content
                message = re.sub(url_pattern, '[link]', message)
            else:
                return None  # Just a link, no real content
        
        # Clean extra whitespace
        message = ' '.join(message.split())
        
        # Remove if now empty after cleaning
        if not message or len(message) < 3:
            return None
        
        return message
    
    def create_conversations(self, messages, min_turn_length=2, max_turn_length=8):
        """
        Create conversation turns: Other person asks → You respond
        IMPROVED: Better turn detection and context preservation
        
        Args:
            messages: List of parsed messages
            min_turn_length: Minimum messages in a conversation
            max_turn_length: Maximum messages to include (REDUCED from 10 to 8)
        """
        conversations = []
        current_convo = []
        last_sender = None
        messages_since_you = 0
        
        for msg in messages:
            sender = msg['sender']
            message = msg['message']
            
            # Pre-clean message
            message = self.clean_message_content(message)
            if not message or not self.is_valid_message(message):
                continue
            
            # Determine role
            if sender == self.your_name:
                role = 'assistant'
                self.stats['your_messages'] += 1
                messages_since_you = 0
            else:
                role = 'user'
                messages_since_you += 1
            
            # IMPROVED: Break conversation if too many user messages without your response
            # This prevents training on long monologues where you didn't participate
            if messages_since_you > 3:
                if len(current_convo) >= min_turn_length:
                    conversations.append(self.filter_conversation(current_convo))
                current_convo = []
                messages_since_you = 0
            
            # Build conversation
            current_convo.append({
                'role': role,
                'content': message
            })
            
            # End conversation if reached max length
            if len(current_convo) >= max_turn_length:
                if len(current_convo) >= min_turn_length:
                    conversations.append(self.filter_conversation(current_convo))
                current_convo = []
                messages_since_you = 0
            
            last_sender = sender
        
        # Add remaining conversation
        if len(current_convo) >= min_turn_length:
            conversations.append(self.filter_conversation(current_convo))
        
        return conversations
    
    def filter_conversation(self, convo):
        """
        Filter and balance conversation - IMPROVED
        - Must have YOUR responses (assistant)
        - Should alternate between user/assistant when possible
        - NO CONCATENATION - keep messages separate
        - Must end with assistant message
        """
        filtered = []
        last_role = None
        
        for msg in convo:
            # If same role as previous, skip it to maintain strict alternation
            if msg['role'] == last_role:
                # Skip duplicates - we want strict user/assistant alternation
                continue
            else:
                filtered.append(msg)
                last_role = msg['role']
        
        # CRITICAL: Ensure it starts with user
        while filtered and filtered[0]['role'] == 'assistant':
            filtered = filtered[1:]
        
        # CRITICAL: Ensure it ends with assistant (your response)
        while filtered and filtered[-1]['role'] == 'user':
            filtered = filtered[:-1]
        
        # Reject if no assistant messages
        if not any(msg['role'] == 'assistant' for msg in filtered):
            return []
        
        # Reject if no alternation (shouldn't happen now but safety)
        for i in range(len(filtered) - 1):
            if filtered[i]['role'] == filtered[i+1]['role']:
                return []  # Broken alternation, reject
        
        return filtered
    
    def process_directory(self, input_dir, output_file, min_turn_length=2, max_turn_length=8):
        """
        Process all WhatsApp chat files in directory
        
        Args:
            input_dir: Directory with .txt WhatsApp exports
            output_file: Output JSON file path
            min_turn_length: Minimum conversation length
            max_turn_length: Maximum conversation length (REDUCED)
        """
        input_path = Path(input_dir)
        all_conversations = []
        
        # Find all .txt files
        txt_files = list(input_path.glob('*.txt'))
        
        if not txt_files:
            print(f"❌ No .txt files found in {input_dir}")
            return
        
        print(f"📂 Found {len(txt_files)} chat files")
        print("=" * 70)
        
        for txt_file in txt_files:
            print(f"\n📄 Processing: {txt_file.name}")
            
            # Parse messages
            messages = self.parse_chat_file(txt_file)
            print(f"   • Parsed {len(messages)} raw messages")
            
            # Create conversations
            conversations = self.create_conversations(
                messages, 
                min_turn_length=min_turn_length,
                max_turn_length=max_turn_length
            )
            
            # Filter out empty conversations
            conversations = [c for c in conversations if len(c) >= min_turn_length]
            
            all_conversations.extend(conversations)
            print(f"   • Created {len(conversations)} valid conversations")
        
        # Additional filtering: Remove conversations that are too similar
        print("\n🔄 Deduplicating similar conversations...")
        all_conversations = self.deduplicate_conversations(all_conversations)
        
        # Save to JSON
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Format for training
        training_data = [{"messages": convo} for convo in all_conversations]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, indent=2, ensure_ascii=False)
        
        self.stats['conversations_created'] = len(all_conversations)
        
        # Print statistics
        print("\n" + "=" * 70)
        print("📊 CLEANING STATISTICS")
        print("=" * 70)
        print(f"✅ Total messages parsed: {self.stats['total_messages']}")
        print(f"✅ Your messages found: {self.stats['your_messages']}")
        print(f"✅ Conversations created: {self.stats['conversations_created']}")
        print(f"✅ Avg messages per conversation: {sum(len(c) for c in all_conversations) / len(all_conversations):.1f}")
        print(f"✅ Output saved to: {output_file}")
        
        # Show multiple sample conversations
        if all_conversations:
            print("\n📝 Sample conversations:")
            for i in range(min(3, len(all_conversations))):
                print("-" * 70)
                print(f"Sample {i+1}:")
                sample = all_conversations[i]
                for msg in sample:
                    role_icon = "👤" if msg['role'] == 'user' else "🤖"
                    content_preview = msg['content'][:80] + "..." if len(msg['content']) > 80 else msg['content']
                    print(f"{role_icon} {msg['role'].upper()}: {content_preview}")
            print("-" * 70)
        
        # Warnings
        if self.stats['conversations_created'] < 200:
            print("\n⚠️  WARNING: Less than 200 conversations!")
            print("   Recommendation: Add more chat exports for better diversity")
        
        if self.stats['your_messages'] < 500:
            print("\n⚠️  WARNING: Less than 500 messages from you!")
            print("   Recommendation: Export more active chats")
        
        print("\n✅ Data ready for fine-tuning!")
        print(f"   Use this file: {output_file}")
    
    def deduplicate_conversations(self, conversations):
        """Remove very similar conversations to add diversity"""
        unique_convos = []
        seen_starts = set()
        
        for convo in conversations:
            # Get first 2 messages as fingerprint
            if len(convo) >= 2:
                fingerprint = (convo[0]['content'][:50], convo[1]['content'][:50])
                if fingerprint not in seen_starts:
                    seen_starts.add(fingerprint)
                    unique_convos.append(convo)
            else:
                unique_convos.append(convo)
        
        removed = len(conversations) - len(unique_convos)
        if removed > 0:
            print(f"   • Removed {removed} duplicate conversations")
        
        return unique_convos


# Example usage
if __name__ == "__main__":
    # CONFIGURATION - CHANGE THESE
    YOUR_NAME = "Sarthak"  # Your name in WhatsApp
    INPUT_DIR = "data/raw_data"  # Folder with WhatsApp .txt exports
    OUTPUT_FILE = "data/cleaned/cleaned_conversations_v3.json"  # v3 for improved version
    MIN_TURN_LENGTH = 4  # INCREASED from 2 - longer conversations are better
    MAX_TURN_LENGTH = 8  # REDUCED from 10 - shorter to prevent context overload
    
    print("🧹 WhatsApp Chat Cleaner for LLM Fine-tuning (IMPROVED)")
    print("=" * 70)
    print(f"📝 Your name: {YOUR_NAME}")
    print(f"📂 Input directory: {INPUT_DIR}")
    print(f"💾 Output file: {OUTPUT_FILE}")
    print(f"🔢 Turn length: {MIN_TURN_LENGTH}-{MAX_TURN_LENGTH} messages")
    print("=" * 70)
    
    # Create cleaner instance
    cleaner = WhatsAppCleaner(your_name=YOUR_NAME)
    
    # Process all chats
    cleaner.process_directory(
        input_dir=INPUT_DIR,
        output_file=OUTPUT_FILE,
        min_turn_length=MIN_TURN_LENGTH,
        max_turn_length=MAX_TURN_LENGTH
    )
    
    print("\n🎯 Next steps:")
    print("  1. Review the sample conversations above")
    print("  2. Check if they look natural and diverse")
    print("  3. Update training script to use: cleaned_conversations_v3.json")
    print("  4. If good → run your anti-overfitting training script")
    print("=" * 70)