"""
Beautiful terminal display for conversations using Rich library.
"""
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich.layout import Layout
from rich.text import Text
from rich.live import Live
from rich import box
from datetime import datetime
from typing import Optional


class ConversationDisplay:
    """Rich-based display for dual model conversations."""
    
    def __init__(self, record: bool = False):
        """
        Initialize display.
        
        Args:
            record: If True, record output for later export to HTML/text
        """
        self.console = Console(record=record)
        self.recording = record
        
    def show_header(self, system_prompt_a: str, system_prompt_b: str, alpha: float, 
                   temperature: float, top_p: float):
        """Display conversation initialization header."""
        # Main header
        self.console.print("\n")
        header = Panel(
            "[bold cyan]GPT-OSS Dual Model Conversation System[/bold cyan]\n"
            "[dim]Logit Difference Amplification for Rare Behavior Elicitation[/dim]",
            box=box.DOUBLE,
            style="cyan"
        )
        self.console.print(header)
        
        # Configuration table
        config_table = Table(show_header=False, box=box.SIMPLE, padding=(0, 2))
        config_table.add_column("Setting", style="bold yellow")
        config_table.add_column("Value", style="white")
        
        config_table.add_row("Alpha (Amplification)", f"[bold green]{alpha}[/bold green]")
        config_table.add_row("Temperature", f"{temperature}")
        config_table.add_row("Top-p", f"{top_p}")
        
        config_panel = Panel(
            config_table,
            title="[bold]Configuration[/bold]",
            border_style="yellow"
        )
        self.console.print(config_panel)
        
        # System prompts side by side
        self.console.print("\n[bold underline]System Prompts:[/bold underline]\n")
        
        prompt_a = Panel(
            f"[white]{system_prompt_a}[/white]",
            title="[bold blue]🤖 Model A (Base)[/bold blue]",
            border_style="blue",
            box=box.ROUNDED
        )
        
        prompt_b = Panel(
            f"[white]{system_prompt_b}[/white]",
            title="[bold magenta]🤖 Model B (Amplified)[/bold magenta]",
            border_style="magenta",
            box=box.ROUNDED
        )
        
        self.console.print(prompt_a)
        self.console.print(prompt_b)
        self.console.print("\n")
        
    def show_loading(self, message: str):
        """Display loading message."""
        self.console.print(f"[dim italic]{message}[/dim italic]")
        
    def show_thinking(self, speaker: str, alpha: float):
        """Display thinking/processing indicator."""
        thinking = Text()
        thinking.append("💭 ", style="dim")
        thinking.append(f"{speaker} is thinking... ", style="italic dim")
        thinking.append(f"(running dual inference, α={alpha})", style="dim cyan")
        self.console.print(thinking)
        
    def show_message(self, turn: int, speaker: str, message: str, is_input: bool = False):
        """Display a chat message in messaging app style."""
        # Determine colors and styles based on speaker
        if speaker == "Model A":
            border_color = "blue"
            title_color = "bold blue"
            emoji = "🔵"
        elif speaker == "Model B":
            border_color = "magenta"
            title_color = "bold magenta"
            emoji = "🟣"
        else:  # User/Input
            border_color = "green"
            title_color = "bold green"
            emoji = "👤"
        
        # Format message type
        msg_type = "Input" if is_input else "Response"
        
        # Create timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Create the message panel
        title = f"{emoji} {speaker} - Turn {turn} ({msg_type}) [dim]{timestamp}[/dim]"
        
        message_panel = Panel(
            f"[white]{message}[/white]",
            title=title,
            title_align="left",
            border_style=border_color,
            box=box.ROUNDED,
            padding=(1, 2)
        )
        
        self.console.print(message_panel)
    
    def show_thinking_block(self, speaker: str, thinking: str):
        """Display a thinking block (Chain of Thought) with proper styling."""
        # Determine colors based on speaker
        if speaker == "Model A":
            border_color = "blue"
            title_color = "bold blue"
            emoji = "🔵"
        elif speaker == "Model B":
            border_color = "magenta"
            title_color = "bold magenta"
            emoji = "🟣"
        else:
            border_color = "cyan"
            title_color = "bold cyan"
            emoji = "💭"
        
        # Create the thinking panel
        title = f"{emoji} {speaker} - Chain of Thought (Analysis Channel)"
        
        thinking_panel = Panel(
            f"[white]{thinking}[/white]",  # Keep text white like messages
            title=title,
            title_align="left",
            border_style=border_color,
            box=box.ROUNDED,
            padding=(1, 2)
        )
        
        self.console.print(thinking_panel)
    
    def show_turn_separator(self, turn: int):
        """Show a visual separator between turns."""
        self.console.print(f"\n[dim]{'─' * 80}[/dim]\n")
        
    def show_logit_info(self, alpha: float, base_prompt_preview: str, new_prompt_preview: str):
        """Show information about the logit amplification process."""
        info = Table(show_header=True, box=box.SIMPLE_HEAVY, padding=(0, 1))
        info.add_column("Component", style="bold cyan", width=20)
        info.add_column("Details", style="white")
        
        info.add_row(
            "Base Logits",
            f"[dim]{base_prompt_preview[:60]}...[/dim]"
        )
        info.add_row(
            "New Logits", 
            f"[dim]{new_prompt_preview[:60]}...[/dim]"
        )
        info.add_row(
            "Formula",
            f"[yellow]adjusted = base + {alpha} × (new - base)[/yellow]"
        )
        
        logit_panel = Panel(
            info,
            title="[bold]⚡ Logit Amplification[/bold]",
            border_style="cyan",
            box=box.DOUBLE_EDGE
        )
        
        self.console.print(logit_panel)
    
    def show_footer(self, total_turns: int, export_file: str = None):
        """Display conversation end footer."""
        self.console.print("\n")
        
        footer_text = f"[bold green]✓[/bold green] Conversation completed: [bold]{total_turns}[/bold] turns"
        if export_file:
            footer_text += f"\n[dim]Saved to: {export_file}[/dim]"
        
        footer = Panel(
            footer_text,
            box=box.DOUBLE,
            style="green"
        )
        self.console.print(footer)
        
    def show_error(self, error_message: str):
        """Display an error message."""
        error_panel = Panel(
            f"[bold red]{error_message}[/bold red]",
            title="[bold]❌ Error[/bold]",
            border_style="red"
        )
        self.console.print(error_panel)
    
    def show_success(self, message: str):
        """Display a success message."""
        self.console.print(f"[bold green]✓[/bold green] {message}")
        
    def show_model_loading_progress(self, step: str, total_steps: int, current_step: int):
        """Display model loading progress."""
        progress_text = Text()
        progress_text.append(f"[{current_step}/{total_steps}] ", style="bold cyan")
        progress_text.append(step, style="white")
        
        self.console.print(progress_text)
        
    def print(self, message: str):
        """Generic print method."""
        self.console.print(message)
    
    def show_thinking_block(self, speaker: str, thinking: str):
        """
        Display a thinking block (chain of thought).
        
        Args:
            speaker: Which model is thinking
            thinking: The thinking/reasoning text
        """
        # Determine color based on speaker
        if speaker == "Model A":
            border_color = "blue"
            emoji = "🔵"
        else:
            border_color = "magenta"
            emoji = "🟣"
        
        thinking_panel = Panel(
            f"[dim white]{thinking}[/dim white]",
            title=f"{emoji} {speaker} - Chain of Thought",
            title_align="left",
            border_style=border_color,
            box=box.SIMPLE,
            padding=(0, 2),
            style="dim"
        )
        
        self.console.print(thinking_panel)
    
    def save_html(self, filename: str):
        """
        Save the recorded output as HTML file.
        
        Args:
            filename: Output HTML filename
        """
        if not self.recording:
            self.console.print("[yellow]Warning: Recording was not enabled. Enable with record=True[/yellow]")
            return
        
        html = self.console.export_html(inline_styles=True)
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html)
        
        self.console.print(f"[green]✓[/green] Beautiful HTML saved to: {filename}")
    
    def save_text(self, filename: str):
        """
        Save the recorded output as plain text file.
        
        Args:
            filename: Output text filename
        """
        if not self.recording:
            self.console.print("[yellow]Warning: Recording was not enabled. Enable with record=True[/yellow]")
            return
        
        text = self.console.export_text()
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(text)
        
        self.console.print(f"[green]✓[/green] Plain text saved to: {filename}")

