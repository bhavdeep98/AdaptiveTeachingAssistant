"""
Agentic Planning Module for Adaptive Teaching Assistant
======================================================

This module implements a context-aware planning agent that follows OpenAI Academy
best practices for K-12 education:

1. Loads student vectors, mastery data, and technique effectiveness
2. Plans lessons using contextual information and clear prompting strategies
3. Updates embeddings based on session outcomes (continual learning)
4. Follows the ASK → WAIT pattern for teacher interaction
5. Incorporates Custom GPT principles for specialized, consistent responses

Based on: 
- OpenAI Academy K-12 Building Custom GPTs best practices
- ChatGPT Study Mode patterns
- Mastering Your Prompts strategies
"""

import json
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import streamlit as st
import logging

logger = logging.getLogger(__name__)

@dataclass
class StudentSummary:
    """Student base context summary following OpenAI Academy schemas."""
    student_id: str
    grade: str = ""
    strengths: List[str] = None
    pace: str = "moderate"  # slow, moderate, fast
    modality_preferences: List[str] = None  # visual, auditory, kinesthetic, etc.
    accommodations: List[str] = None
    sel_notes: str = ""
    engagement_baseline: str = "medium"  # low, medium, high
    goals: List[str] = None
    constraints: Dict[str, Any] = None
    last_updated: str = ""
    
    def __post_init__(self):
        if self.strengths is None:
            self.strengths = []
        if self.modality_preferences is None:
            self.modality_preferences = ["visual", "reading_writing"]
        if self.accommodations is None:
            self.accommodations = []
        if self.goals is None:
            self.goals = []
        if self.constraints is None:
            self.constraints = {}

@dataclass
class TopicMastery:
    """Topic mastery context summary with confidence indicators."""
    student_id: str
    subject: str
    topic: str
    readiness_band: str = "on-level"  # pre-requisite, on-level, stretch
    mastery_estimate: float = 0.5  # 0-1
    confidence: float = 0.5  # 0-1
    likely_misconceptions: List[Dict[str, str]] = None
    prerequisites: List[Dict[str, Any]] = None
    evidence_notes: str = ""
    last_assessed: str = ""
    
    def __post_init__(self):
        if self.likely_misconceptions is None:
            self.likely_misconceptions = []
        if self.prerequisites is None:
            self.prerequisites = []

@dataclass
class TechProfile:
    """Technique effectiveness profile with evidence counts."""
    student_id: str
    techniques: List[Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.techniques is None:
            self.techniques = []

@dataclass
class LessonPlan:
    """Complete lesson plan structure following K-12 best practices."""
    objectives: List[str]
    plan_brief: List[str]
    direct_instruction: Dict[str, Any]
    checks_for_understanding: Dict[str, Any]
    discussion: Dict[str, Any]
    activity: Dict[str, Any]
    assignment: Dict[str, Any]
    misconceptions_and_fixes: List[Dict[str, str]]
    materials: List[str]
    time_budget: Dict[str, int]
    exit_ticket: Dict[str, Any]
    why_these_choices: str
    differentiation: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.differentiation is None:
            self.differentiation = {"support": [], "stretch": []}
    
    def to_dict(self):
        return asdict(self)

class AgenticPlanner:
    """
    Context-aware planning agent with continual learning.
    
    Implements OpenAI Academy best practices:
    - Clear, specific instructions (like Custom GPT training)
    - Reference to uploaded knowledge (student context)
    - Structured conversation starters
    - Evidence-based decision making
    """
    
    def __init__(self, db, embedding_model=None):
        self.db = db
        self.embedding_model = embedding_model
        self.planning_state = "initial"  # initial, scoping, prior_knowledge, planning, confirming, finalizing
        self.current_plan = None
        self.session_data = {}
        
        # Planning system prompt following OpenAI Academy prompt mastery guidelines
        self.system_prompt = self._build_system_prompt()
        
        # Technique effectiveness database (default high-impact strategies from research)
        self.default_techniques = [
            {"id": "worked_examples", "name": "Worked Examples", "effectiveness": 0.75},
            {"id": "think_pair_share", "name": "Think-Pair-Share", "effectiveness": 0.70},
            {"id": "mini_whiteboards", "name": "Mini Whiteboards", "effectiveness": 0.65},
            {"id": "exit_tickets", "name": "Exit Tickets", "effectiveness": 0.68},
            {"id": "graphic_organizers", "name": "Graphic Organizers", "effectiveness": 0.62},
            {"id": "spaced_retrieval", "name": "Spaced Retrieval Practice", "effectiveness": 0.78},
            {"id": "peer_tutoring", "name": "Peer Tutoring", "effectiveness": 0.72},
            {"id": "formative_assessment", "name": "Formative Assessment", "effectiveness": 0.73}
        ]
    
    def _build_system_prompt(self) -> str:
        """Build system prompt following OpenAI Academy mastering prompts guidelines."""
        return """You are an instructional planning agent specialized in K-12 education.

**Your Role**: Create teacher-ready lesson plans using contextual student data, mastery information, and technique effectiveness profiles. You follow an ASK → WAIT pattern and provide clear justifications for all recommendations.

**Your Expertise**:
- Differentiated instruction based on student readiness bands
- Evidence-based technique selection using effectiveness data
- Culturally responsive teaching practices
- Universal Design for Learning (UDL) principles

**Your Process**:
1. Ask specific questions about topic, grade, and learning goals → WAIT for response
2. Inquire about prior knowledge and known misconceptions → WAIT for response  
3. Generate draft plan using student context summaries → ASK for feedback
4. Finalize plan with teacher edits and save for implementation

**Context You Use**:
- StudentSummary: pace, modality preferences, accommodations, engagement baseline
- TopicMastery: readiness band, mastery estimate, likely misconceptions
- TechProfile: ranked techniques with effectiveness scores and evidence counts

**Your Output Must Include**:
- Measurable objectives aligned to grade-level standards
- Differentiated instruction with multiple entry points
- Formative assessment with systematic sampling strategies
- Materials list and realistic time budgets
- Misconception anticipation and intervention strategies
- Clear justification tied to student context

**Your Tone**: Professional, supportive, evidence-based. Always explain WHY you chose specific strategies based on the student data provided."""

    def load_context(self, username: str, subject: str = "", topic: str = "") -> Tuple[StudentSummary, TopicMastery, TechProfile]:
        """Load student context from database with fallback defaults."""
        try:
            # Load student vector with comprehensive defaults
            student_data = self.db.get_student_vector(username) or {}
            student_summary = StudentSummary(
                student_id=username,
                grade=student_data.get("grade", "10"),
                strengths=student_data.get("strengths", ["analytical thinking", "collaboration"]),
                pace=student_data.get("pace", "moderate"),
                modality_preferences=student_data.get("modality_preferences", ["visual", "reading_writing"]),
                accommodations=student_data.get("accommodations", []),
                sel_notes=student_data.get("sel_notes", ""),
                engagement_baseline=student_data.get("engagement_baseline", "medium"),
                goals=student_data.get("goals", ["understand core concepts", "apply knowledge"]),
                constraints=student_data.get("constraints", {"time_minutes": 50, "materials": ["basic classroom supplies"]}),
                last_updated=student_data.get("last_updated", "")
            )
            
            # Load topic mastery with intelligent defaults
            topic_mastery = TopicMastery(student_id=username, subject=subject, topic=topic)
            if subject and topic:
                mastery_data = self.db.get_mastery(username, subject, topic, "") or {}
                topic_mastery.mastery_estimate = mastery_data.get("knowledge_score", 50) / 100.0
                topic_mastery.confidence = mastery_data.get("confidence", 0.5)
                topic_mastery.evidence_notes = mastery_data.get("evidence_notes", "")
                topic_mastery.likely_misconceptions = mastery_data.get("misconceptions", [])
                
                # Determine readiness band based on mastery
                if topic_mastery.mastery_estimate < 0.3:
                    topic_mastery.readiness_band = "pre-requisite"
                elif topic_mastery.mastery_estimate > 0.7:
                    topic_mastery.readiness_band = "stretch"
                else:
                    topic_mastery.readiness_band = "on-level"
            
            # Load technique profile with research-based defaults
            tech_data = self.db.get_technique_profile(username)
            if not tech_data.get("techniques"):
                # Use default techniques for cold start
                tech_data["techniques"] = self.default_techniques[:5]  # Top 5 techniques
            
            tech_profile = TechProfile(student_id=username, techniques=tech_data.get("techniques", []))
            
            return student_summary, topic_mastery, tech_profile
            
        except Exception as e:
            logger.error(f"Error loading context for {username}: {e}")
            # Return safe defaults
            return (
                StudentSummary(student_id=username, grade="10"),
                TopicMastery(student_id=username, subject=subject, topic=topic),
                TechProfile(student_id=username, techniques=self.default_techniques[:5])
            )
    
    def start_planning_session(self, username: str) -> str:
        """Start a new planning session with clear, specific prompting."""
        self.planning_state = "scoping"
        self.session_data = {"username": username, "start_time": datetime.now().isoformat()}
        
        # Following OpenAI Academy conversation starter best practices
        return """🎯 **Lesson Planning Assistant**

I'll help you create a personalized lesson plan using your student's learning profile and evidence-based teaching strategies.

**Step 1: Learning Goal & Context**

Please provide:
1. **Topic**: What specific concept or skill?
2. **Grade Level**: What grade are you teaching?
3. **Learning Objective**: What should students understand or be able to do by the end?
4. **Time Available**: How many minutes for this lesson?

Example: "Fractions, Grade 4, Students will compare fractions with like denominators, 45 minutes"

*(I'll wait for your response before continuing)*"""
    
    def process_scoping_response(self, response: str, username: str) -> str:
        """Process teacher's scoping response with intelligent parsing."""
        try:
            # Simple parsing - in production, use NLP
            parts = [part.strip() for part in response.split(',')]
            
            self.session_data.update({
                "topic": parts[0] if len(parts) > 0 else "Unknown Topic",
                "grade": parts[1] if len(parts) > 1 else "10",
                "objective": parts[2] if len(parts) > 2 else "Understand the concept",
                "time_minutes": int(''.join(filter(str.isdigit, parts[3]))) if len(parts) > 3 and any(c.isdigit() for c in parts[3]) else 50
            })
            
            self.planning_state = "prior_knowledge"
            
            return f"""**Great!** Planning for: **{self.session_data['topic']}** (Grade {self.session_data['grade']})
**Objective**: {self.session_data['objective']}
**Time**: {self.session_data['time_minutes']} minutes

**Step 2: Prior Knowledge Check**

To design the right entry point and difficulty level:

1. **What do students already know** about this topic? (e.g., "They understand basic multiplication but struggle with word problems")

2. **Any known misconceptions** you want to address? (e.g., "Some think area is just length + width")

3. **Student needs**: Are there specific accommodations, language supports, or engagement strategies I should consider?

*(I'll use this to customize the plan for your students)*"""
            
        except Exception as e:
            logger.error(f"Error parsing scoping response: {e}")
            return "I didn't catch all the details. Could you please provide: Topic, Grade, Learning Objective, and Time Available (separated by commas)?"
    
    def process_prior_knowledge_response(self, response: str, username: str) -> str:
        """Process prior knowledge response and generate contextualized plan."""
        self.session_data["prior_knowledge"] = response
        self.session_data["teacher_notes"] = response  # Store for plan generation
        self.planning_state = "planning"
        
        # Load student context
        student_summary, topic_mastery, tech_profile = self.load_context(
            username, 
            self.session_data.get("subject", "General"), 
            self.session_data["topic"]
        )
        
        # Generate plan using context-aware algorithm
        plan = self._generate_lesson_plan(student_summary, topic_mastery, tech_profile)
        self.current_plan = plan
        self.planning_state = "confirming"
        
        plan_text = self._format_plan_for_display(plan)
        context_summary = self._format_context_summary(student_summary, topic_mastery, tech_profile)
        
        return f"""**📋 Draft Lesson Plan**

{plan_text}

---

**🎯 Context & Rationale**

{context_summary}

**🔄 Your Turn**

What would you like to adjust? You can:
- Modify timing, activities, or materials
- Add specific misconceptions to address  
- Request different differentiation strategies
- Change the assessment approach

Or simply say "looks good" to finalize and save this plan.

*(I'll wait for your feedback)*"""
    
    def _generate_lesson_plan(self, student: StudentSummary, mastery: TopicMastery, tech: TechProfile) -> LessonPlan:
        """Generate lesson plan using context-aware, evidence-based selection."""
        # Select top techniques based on effectiveness and student preferences
        top_techniques = tech.techniques[:4] if tech.techniques else self.default_techniques[:4]
        
        # Adapt timing based on student pace and available time
        base_time = self.session_data.get("time_minutes", 50)
        pace_multiplier = {"slow": 1.3, "moderate": 1.0, "fast": 0.8}.get(student.pace, 1.0)
        
        # Determine cognitive load and scaffolding needs
        readiness_level = mastery.readiness_band
        needs_scaffolding = readiness_level == "pre-requisite" or mastery.mastery_estimate < 0.4
        
        # Build objectives
        main_objective = self.session_data.get("objective", f"Understand {self.session_data['topic']}")
        objectives = [
            main_objective,
            f"Demonstrate understanding through {self._select_assessment_type(student, mastery)}",
        ]
        
        # Add differentiated objective if needed
        if needs_scaffolding:
            objectives.append("Use provided supports to engage with grade-level content")
        elif readiness_level == "stretch":
            objectives.append("Apply understanding to novel or complex situations")
        
        # Time allocation based on research and student needs
        direct_time = int((12 * pace_multiplier) * (base_time / 50))  # Scale to available time
        activity_time = int((20 * pace_multiplier) * (base_time / 50))
        cfu_time = int((8 * pace_multiplier) * (base_time / 50))
        
        # Select primary modalities
        primary_modality = student.modality_preferences[0] if student.modality_preferences else "visual"
        secondary_modality = student.modality_preferences[1] if len(student.modality_preferences) > 1 else "reading_writing"
        
        plan = LessonPlan(
            objectives=objectives,
            plan_brief=[
                f"Hook using {primary_modality} entry point",
                f"Direct instruction with {top_techniques[0]['name']}",
                f"CFU using {top_techniques[1]['name'] if len(top_techniques) > 1 else 'questioning'}",
                f"Collaborative activity ({secondary_modality} focus)",
                "Formative assessment and closure"
            ],
            direct_instruction={
                "approach": top_techniques[0]['name'],
                "duration_minutes": direct_time,
                "key_points": [
                    f"Core concept: {self.session_data['topic']}",
                    "Real-world connections and relevance",
                    "Build on prior knowledge"
                ],
                "modality": primary_modality,
                "scaffolding_level": "high" if needs_scaffolding else "moderate"
            },
            checks_for_understanding={
                "method": top_techniques[1]['name'] if len(top_techniques) > 1 else "exit_tickets",
                "frequency": "Every 5-7 minutes",
                "sampling": "Strategic sampling: 2-3 struggling, 2-3 on-level, 1-2 advanced",
                "duration_minutes": cfu_time,
                "tools": ["hand signals", "mini whiteboards", "partner checks"]
            },
            discussion={
                "prompt": f"How does {self.session_data['topic']} connect to what we learned before?",
                "structure": "think_pair_share" if "collaborative" in student.modality_preferences else "guided_whole_group",
                "duration_minutes": 8,
                "differentiation": "Sentence starters for ELs, visual supports"
            },
            activity={
                "type": self._select_activity_type(student, mastery),
                "duration_minutes": activity_time,
                "materials": self._generate_materials_list(primary_modality, self.session_data['topic']),
                "differentiation": self._build_differentiation_strategies(student, mastery)
            },
            assignment={
                "type": "practice_problems_with_reflection",
                "criteria": f"Demonstrate {main_objective.lower()} with 80% accuracy",
                "due": "Next class",
                "differentiation": "Choice in format (written, visual, oral explanation)"
            },
            misconceptions_and_fixes=self._build_misconception_strategies(mastery, self.session_data.get("teacher_notes", "")),
            materials=self._generate_materials_list(primary_modality, self.session_data['topic']),
            time_budget={
                "hook_opening": 5,
                "direct_instruction": direct_time,
                "cfu_discussion": cfu_time,
                "activity": activity_time,
                "closure_assessment": max(5, base_time - direct_time - activity_time - cfu_time - 5)
            },
            exit_ticket={
                "question": f"In your own words, explain one key thing about {self.session_data['topic']}",
                "format": "written" if "reading_writing" in student.modality_preferences else "verbal_or_visual",
                "success_criteria": "Uses key vocabulary and shows understanding"
            },
            why_these_choices=self._generate_rationale(student, mastery, tech, top_techniques),
            differentiation=self._build_differentiation_strategies(student, mastery)
        )
        
        return plan
    
    def _select_assessment_type(self, student: StudentSummary, mastery: TopicMastery) -> str:
        """Select appropriate assessment based on student preferences and readiness."""
        if "kinesthetic" in student.modality_preferences:
            return "hands-on demonstration"
        elif "visual" in student.modality_preferences:
            return "visual representation or diagram"
        elif mastery.mastery_estimate < 0.4:
            return "guided practice with feedback"
        else:
            return "independent application"
    
    def _select_activity_type(self, student: StudentSummary, mastery: TopicMastery) -> str:
        """Select activity type based on modality preferences and readiness."""
        modalities = student.modality_preferences
        
        if "kinesthetic" in modalities:
            return "hands_on_manipulatives"
        elif "collaborative" in modalities or "auditory" in modalities:
            return "collaborative_problem_solving"
        elif mastery.mastery_estimate > 0.7:
            return "project_based_application"
        else:
            return "guided_practice_with_scaffolds"
    
    def _generate_materials_list(self, primary_modality: str, topic: str) -> List[str]:
        """Generate appropriate materials list based on modality and topic."""
        base_materials = ["whiteboard", "student notebooks", "timer"]
        
        modality_materials = {
            "visual": ["chart paper", "colored markers", "graphic organizers"],
            "auditory": ["audio recordings", "discussion cards"],
            "kinesthetic": ["manipulatives", "movement cards", "hands-on materials"],
            "reading_writing": ["handouts", "journal prompts", "reference sheets"]
        }
        
        materials = base_materials + modality_materials.get(primary_modality, [])
        
        # Add topic-specific materials
        topic_lower = topic.lower()
        if "math" in topic_lower or "fraction" in topic_lower or "algebra" in topic_lower:
            materials.extend(["calculators", "fraction tiles", "number lines"])
        elif "science" in topic_lower:
            materials.extend(["lab materials", "observation sheets"])
        elif "reading" in topic_lower or "literature" in topic_lower:
            materials.extend(["texts", "reading guides"])
        
        return list(set(materials))  # Remove duplicates
    
    def _build_differentiation_strategies(self, student: StudentSummary, mastery: TopicMastery) -> Dict[str, Any]:
        """Build comprehensive differentiation strategies."""
        supports = []
        stretches = []
        
        # Universal supports
        supports.extend([
            "Visual supports and graphic organizers",
            "Partner collaboration opportunities",
            "Multiple examples and non-examples"
        ])
        
        # Readiness-based differentiation
        if mastery.readiness_band == "pre-requisite" or mastery.mastery_estimate < 0.4:
            supports.extend([
                "Step-by-step process guides",
                "Vocabulary support sheets",
                "Extra practice with immediate feedback",
                "Peer tutoring partnerships"
            ])
        
        if mastery.readiness_band == "stretch" or mastery.mastery_estimate > 0.7:
            stretches.extend([
                "Extension problems with real-world applications",
                "Leadership roles in group activities",
                "Independent research opportunities",
                "Mentor role for struggling peers"
            ])
        
        # Accommodation-based supports
        if student.accommodations:
            supports.extend([f"Accommodation: {acc}" for acc in student.accommodations])
        
        return {
            "support": supports,
            "stretch": stretches,
            "modality_adaptations": [f"Primary: {student.modality_preferences[0] if student.modality_preferences else 'visual'}",
                                   f"Secondary: {student.modality_preferences[1] if len(student.modality_preferences) > 1 else 'mixed'}"]
        }
    
    def _build_misconception_strategies(self, mastery: TopicMastery, teacher_notes: str) -> List[Dict[str, str]]:
        """Build misconception identification and intervention strategies."""
        misconceptions = []
        
        # Add known misconceptions from mastery data
        if mastery.likely_misconceptions:
            misconceptions.extend(mastery.likely_misconceptions)
        
        # Parse teacher notes for additional misconceptions
        if "misconception" in teacher_notes.lower():
            misconceptions.append({
                "misconception": "From teacher notes: " + teacher_notes,
                "diagnostic": "Observe student work and explanations",
                "fix": "Address through explicit instruction and practice"
            })
        
        # Add topic-specific common misconceptions
        topic = self.session_data.get('topic', '').lower()
        if "fraction" in topic:
            misconceptions.append({
                "misconception": "Thinking larger denominator means larger fraction",
                "diagnostic": "Ask students to compare 1/3 and 1/5",
                "fix": "Use visual models and concrete examples"
            })
        elif "algebra" in topic:
            misconceptions.append({
                "misconception": "Moving terms across equals sign without changing sign",
                "diagnostic": "Watch for sign errors in equation solving",
                "fix": "Emphasize 'doing the same thing to both sides'"
            })
        
        return misconceptions if misconceptions else [
            {
                "misconception": f"Common confusion about {self.session_data.get('topic', 'this concept')}",
                "diagnostic": "Monitor student explanations and work samples",
                "fix": "Use concrete examples and explicit instruction"
            }
        ]
    
    def _generate_rationale(self, student: StudentSummary, mastery: TopicMastery, 
                          tech: TechProfile, top_techniques: List[Dict[str, Any]]) -> str:
        """Generate clear rationale for pedagogical choices."""
        technique_names = [t['name'] for t in top_techniques[:2]]
        effectiveness_scores = [f"{t['effectiveness']:.0%}" for t in top_techniques[:2]]
        
        return f"""**Pedagogical Rationale:**

**Student-Centered Design**: Adapted for {student.pace} pace learner with {'/'.join(student.modality_preferences[:2])} preferences and {mastery.readiness_band} readiness level.

**Evidence-Based Techniques**: Using {technique_names[0]} ({effectiveness_scores[0]} effectiveness) for direct instruction and {technique_names[1] if len(technique_names) > 1 else 'formative assessment'} ({effectiveness_scores[1] if len(effectiveness_scores) > 1 else '70%'} effectiveness) for checks.

**Differentiation**: {'High scaffolding' if mastery.mastery_estimate < 0.4 else 'Moderate scaffolding'} with multiple entry points and {'stretch opportunities' if mastery.mastery_estimate > 0.7 else 'foundational support'}.

**Engagement**: Leveraging {student.engagement_baseline} baseline engagement through {student.modality_preferences[0] if student.modality_preferences else 'multi-modal'} approaches and collaborative structures."""

    def _format_plan_for_display(self, plan: LessonPlan) -> str:
        """Format plan for teacher review with clear structure."""
        total_time = sum(plan.time_budget.values())
        
        return f"""
**📝 Plan Overview** ({total_time} minutes)
{chr(10).join([f'• {item}' for item in plan.plan_brief])}

**🎯 Objectives**
{chr(10).join([f'• {obj}' for obj in plan.objectives])}

**📚 Direct Instruction** ({plan.direct_instruction['duration_minutes']} min)
• **Approach**: {plan.direct_instruction['approach']}
• **Focus**: {plan.direct_instruction['modality']} learning with {plan.direct_instruction.get('scaffolding_level', 'moderate')} scaffolding
• **Key Points**: {', '.join(plan.direct_instruction['key_points'])}

**✅ Checks for Understanding** ({plan.checks_for_understanding['duration_minutes']} min)
• **Method**: {plan.checks_for_understanding['method']}
• **Sampling**: {plan.checks_for_understanding['sampling']}
• **Tools**: {', '.join(plan.checks_for_understanding.get('tools', []))}

**🤝 Activity** ({plan.activity['duration_minutes']} min)
• **Type**: {plan.activity['type']}
• **Materials**: {', '.join(plan.activity.get('materials', plan.materials)[:3])}
• **Support**: {'; '.join(plan.differentiation['support'][:2])}

**📊 Assessment & Closure**
• **Exit Ticket**: {plan.exit_ticket['question']}
• **Success Criteria**: {plan.exit_ticket.get('success_criteria', 'Shows understanding')}

**🧠 Misconceptions to Watch**
{chr(10).join([f"• {m.get('misconception', 'N/A')} → {m.get('fix', 'Address explicitly')}" for m in plan.misconceptions_and_fixes[:2]])}

**📦 Materials**: {', '.join(plan.materials[:5])}{'...' if len(plan.materials) > 5 else ''}
"""

    def _format_context_summary(self, student: StudentSummary, mastery: TopicMastery, tech: TechProfile) -> str:
        """Format context summary for transparency."""
        top_techniques = [f"{t['name']} ({t['effectiveness']:.0%})" for t in tech.techniques[:2]]
        
        return f"""**Student Profile**: {student.pace.title()} pace, {'/'.join(student.modality_preferences[:2])} modalities, {student.engagement_baseline} engagement baseline

**Topic Readiness**: {mastery.readiness_band.title()} level ({mastery.mastery_estimate:.0%} estimated mastery)

**Top Techniques**: {', '.join(top_techniques) if top_techniques else 'Research-based defaults'}

**Special Considerations**: {', '.join(student.accommodations) if student.accommodations else 'None noted'}"""

    def finalize_plan(self, edits: str = "") -> Dict[str, Any]:
        """Finalize the lesson plan with teacher edits."""
        if not self.current_plan:
            return {"error": "No plan to finalize"}
        
        # Apply edits (simplified - in production, use structured editing)
        if edits.strip() and not "looks good" in edits.lower():
            self.session_data["teacher_edits"] = edits
            # In a full implementation, parse edits and modify plan accordingly
        
        self.planning_state = "finalized"
        
        # Save plan to database
        plan_data = self.current_plan.to_dict()
        plan_data["session_metadata"] = self.session_data
        plan_data["created_by"] = "agentic_planner_v1"
        plan_data["context_used"] = True
        
        success = self.db.save_lesson_plan(
            self.session_data["username"],
            self.session_data.get("subject", "General"),
            self.session_data["topic"],
            self.session_data["grade"],
            plan_data
        )
        
        return {
            "plan": plan_data,
            "saved": success,
            "ready_for_session": True,
            "summary": f"Lesson plan for {self.session_data['topic']} (Grade {self.session_data['grade']}) created and saved successfully."
        }
    
    def collect_session_outcomes(self, outcomes: Dict[str, Any]) -> str:
        """Process end-of-session outcomes for continual learning."""
        username = self.session_data["username"]
        subject = self.session_data.get("subject", "General")
        topic = self.session_data["topic"]
        
        try:
            # Update mastery using EMA
            if "exit_ticket_score" in outcomes:
                score = float(outcomes["exit_ticket_score"])
                current_mastery = self.db.get_mastery(username, subject, topic, "") or {}
                
                # Exponential moving average update
                confidence = outcomes.get("confidence", 0.8)
                alpha = 0.3 * confidence  # Learning rate scaled by confidence
                
                old_score = current_mastery.get("knowledge_score", 50)
                new_score = (1 - alpha) * old_score + alpha * score
                
                old_success_rate = current_mastery.get("success_rate", 0.5)
                success_indicator = 1.0 if score > 70 else 0.0
                new_success_rate = (1 - alpha) * old_success_rate + alpha * success_indicator
                
                mastery_update = {
                    "knowledge_score": new_score,
                    "success_rate": new_success_rate,
                    "attempts": current_mastery.get("attempts", 0) + 1,
                    "confidence": confidence,
                    "last_practiced": datetime.now().isoformat(),
                    "recency_hours": 0,
                    "evidence_notes": f"Session outcome: {score}% on exit ticket"
                }
                
                self.db.upsert_mastery(username, subject, topic, "", mastery_update)
            
            # Update technique effectiveness
            if "technique_outcomes" in outcomes:
                technique_updates = []
                for tech_name, effectiveness in outcomes["technique_outcomes"].items():
                    technique_id = tech_name.lower().replace(" ", "_").replace("-", "_")
                    technique_updates.append({
                        "technique_id": technique_id,
                        "name": tech_name,
                        "new_effectiveness": float(effectiveness),
                        "confidence": outcomes.get("confidence", "medium")
                    })
                
                self.db.update_technique_effectiveness(username, technique_updates)
            
            # Update student vector if behavioral changes noted
            if "engagement_change" in outcomes or "pace_change" in outcomes:
                student_data = self.db.get_student_vector(username) or {}
                
                if "engagement_change" in outcomes:
                    old_engagement = student_data.get("engagement_baseline", "medium")
                    new_engagement = outcomes["engagement_change"]
                    student_data["engagement_baseline"] = new_engagement
                    student_data["engagement_history"] = student_data.get("engagement_history", []) + [
                        {"date": datetime.now().isoformat(), "old": old_engagement, "new": new_engagement}
                    ]
                
                if "pace_change" in outcomes:
                    student_data["pace"] = outcomes["pace_change"]
                
                student_data["last_updated"] = datetime.now().isoformat()
                self.db.upsert_student_vector(username, student_data)
            
            # Generate summary for next cycle
            summary = f"""🎯 **Session Analysis for {topic}**

**Learning Outcomes**: Exit ticket {outcomes.get('exit_ticket_score', 'N/A')}%, Engagement: {outcomes.get('engagement', 'medium')}, Pacing: {outcomes.get('pacing_notes', 'on track')}

**Technique Effectiveness**: {', '.join([f"{k}: {v:.0%}" for k, v in outcomes.get('technique_outcomes', {}).items()])}

**Next Cycle Recommendations**:
• Adjust difficulty based on {outcomes.get('exit_ticket_score', 70)}% mastery demonstration
• Continue effective techniques: {', '.join(list(outcomes.get('technique_outcomes', {}).keys())[:2])}
• Address misconceptions: {', '.join(outcomes.get('misconceptions_observed', ['Review as needed']))}

**Updated Context**: Student data refreshed for improved future planning."""
            
            return summary
            
        except Exception as e:
            logger.error(f"Error processing session outcomes: {e}")
            return f"Session completed for {topic}. Error updating context - will use current data for next planning cycle."

# Utility functions for integration
def create_study_mode_prompt(mode: str, context: Dict[str, Any]) -> str:
    """Create mode-specific prompts following ChatGPT Study Mode patterns."""
    
    mode_prompts = {
        "explain": f"""Explain {context.get('topic', 'this concept')} clearly using {context.get('modality', 'visual')} approaches. 
                      Break down complex ideas into understandable parts with examples.""",
        
        "quiz": f"""Create a formative quiz on {context.get('topic', 'this topic')} with immediate feedback.
                   Adapt difficulty to {context.get('readiness_band', 'on-level')} level.""",
        
        "flashcards": f"""Generate spaced retrieval flashcards for {context.get('topic', 'key concepts')}.
                         Focus on {context.get('mastery_gaps', 'core vocabulary and relationships')}.""",
        
        "practice_test": f"""Design a comprehensive practice assessment for {context.get('topic', 'this unit')}.
                           Include {context.get('assessment_type', 'multiple choice and short answer')} items.""",
        
        "review_mistakes": f"""Analyze common errors in {context.get('topic', 'this area')} and provide targeted remediation.
                             Focus on {context.get('misconceptions', 'typical misconceptions')}.""",
        
        "summarize": f"""Create a hierarchical summary of {context.get('topic', 'key concepts')}.
                        Organize by {context.get('organization', 'main ideas and supporting details')}.""",
        
        "plan": "Activate lesson planning mode with context-aware recommendations."
    }
    
    return mode_prompts.get(mode, mode_prompts["explain"])


