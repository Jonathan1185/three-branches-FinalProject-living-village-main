"""A role-based villager that follows a terrain-aware daily route."""

from collections import deque

from sandbox.observation_types import ThreeBranchesAction, ThreeBranchesObservation
from sandbox.village import action, day, geometry, layout, me, people, props


class Agent:
    """Visits landmarks by day and lets one resident act as village spokesperson."""

    # One simulation tick represents one second.
    TALK_SECONDS = 35
    EMOTE_RESPONSE_SECONDS = 30
    GUIDE_PAUSE_SECONDS = 5
    CONVERSATION_MENU = (
        "1) Your work\n"
        "2) Your home\n"
        "3) Work and home\n"
        "4) Village news\n"
        "5) Advice\n"
        "6) Goodbye.\n"
        "7) Take me to your home\n"
        "Reply with 1 through 7."
    )
    EMOTE_RESPONSES = {
        "nod": "It is good to see you agree.",
        "shake_head": "Is something the matter?",
        "point": "What are you pointing at?",
        "laugh": "What's so funny?",
        "shrug": "I'm not sure either.",
        "startle": "Are you all right?",
        "sleep": "You look tired. There is a bench nearby.",
        "sweep": "Thank you for keeping our village clean!",
    }

    def reset(self, seed: int, observation: ThreeBranchesObservation) -> None:
        """Give this villager a deterministic role, route, and landmarks."""

        home = me.home(observation)
        own_id = me.player_id(observation)
        npc_ids = sorted(
            str(person["id"])
            for person in people.roster(observation)
            if people.is_npc(str(person["id"]))
        )
        # A single, stable spokesperson prevents the whole cast replying at once.
        self.is_spokesperson = bool(npc_ids) and own_id == npc_ids[0]
        home_building = layout.building(observation, home) if home != "none" else None
        door = layout.doorway(observation, home) if home != "none" else None
        home_center = layout.building_center(observation, home) if home != "none" else None
        self.home_door_cell = (
            layout.nearest_walkable(observation, door) if door is not None else None
        )
        self.sleep_cell = (
            layout.nearest_walkable(observation, home_center) if home_center is not None else None
        )
        pump = next((prop for prop in props.all(observation) if prop["type"] == "pump"), None)
        benches = [prop for prop in props.all(observation) if prop["type"] == "bench"]

        # Homes provide stable identities without relying on Python's randomized hash.
        identity = sum(ord(character) for character in home) + seed
        bench = benches[identity % len(benches)] if benches else None
        routines = (
            ("water carrier", (("collect water", pump, "visit"), ("rest after carrying water", bench, "rest"))),
            ("caretaker", (("inspect the pump", pump, "visit"), ("plan at the bench", bench, "rest"))),
            ("neighbor", (("meet neighbors at the bench", bench, "rest"), ("fetch water", pump, "visit"))),
        )
        self.role, routine = routines[identity % len(routines)]
        self.home_description = "my home"
        if home_building is not None:
            cell = home_building["cell"]
            self.home_description = f"the {home_building['type']} at ({cell['x']}, {cell['y']})"
        self.work_description = {
            "water carrier": "I work as the village water carrier, collecting water from the pump.",
            "caretaker": "I work as the village caretaker, keeping an eye on the pump.",
            "neighbor": "I help my neighbors by meeting them at the bench and fetching water.",
        }[self.role]
        self.farewell_message = {
            "water carrier": "I should get back to the water. Goodbye!",
            "caretaker": "I should return to the pump. Take care!",
            "neighbor": "I should get back to my neighbors. Bye-bye!",
        }[self.role]
        self.path: list[dict] = []

        if self.home_door_cell is not None:
            self.path.append({"task": "leave home", "cell": self.home_door_cell, "kind": "walk"})

        for task, landmark, kind in routine:
            if landmark is not None:
                target = layout.cell_center(observation, landmark["cell"])
                target_cell = layout.nearest_walkable(observation, target)
                if target_cell is not None:
                    self.path.append({"task": task, "cell": target_cell, "kind": kind})

        if self.home_door_cell is not None:
            self.path.append({"task": "return home", "cell": self.home_door_cell, "kind": "walk"})

        self.path_index = 0
        self.cell_path: list[dict] = []
        self.route_goal: dict | None = None
        self.task = self.path[0]["task"] if self.path else "wait for work"
        self.greeted_visitors: set[str] = set()
        self.pending_greetings: set[str] = set()
        self.pending_replies: dict[str, str] = {}
        self.farewell_recipients: set[str] = set()
        self.escort_home = False
        self.escort_visitor_id: str | None = None
        self.talk_steps_remaining = 0
        self.last_visitor_expression = "none"

    def _route(self, observation: ThreeBranchesObservation, start: dict, goal: dict) -> list[dict]:
        """Return the shortest legal cardinal route, including start and goal cells."""

        start_key = (int(start["x"]), int(start["y"]))
        goal_key = (int(goal["x"]), int(goal["y"]))
        frontier = deque([start_key])
        previous: dict[tuple[int, int], tuple[int, int] | None] = {start_key: None}
        frame = layout.frame(observation)
        width, height = int(frame["cells_x"]), int(frame["cells_y"])

        while frontier and goal_key not in previous:
            current = frontier.popleft()
            for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                next_key = current[0] + dx, current[1] + dy
                if (
                    next_key in previous
                    or not 0 <= next_key[0] < width
                    or not 0 <= next_key[1] < height
                ):
                    continue
                current_cell = {"x": current[0], "y": current[1]}
                next_cell = {"x": next_key[0], "y": next_key[1]}
                if layout.can_step(observation, current_cell, next_cell):
                    previous[next_key] = current
                    frontier.append(next_key)

        if goal_key not in previous:
            return []

        route = []
        current: tuple[int, int] | None = goal_key
        while current is not None:
            route.append({"x": current[0], "y": current[1]})
            current = previous[current]
        return list(reversed(route))

    def act(self, observation: ThreeBranchesObservation) -> ThreeBranchesAction:
        """Follow the next legal cell in the current task's route."""

        heading = me.heading(observation)
        here = me.position(observation)
        expression = "wave" if people.seen(observation) else "none"
        audible_ids = {str(person["id"]) for person in people.nearby(observation)}
        visitor = next(
            (person for person in people.seen(observation) if people.is_visitor(str(person["id"]))),
            None,
        )
        visitor_expression = "none"
        responded_to_emote = False
        if visitor is not None:
            visitor_id = str(visitor["id"])
            visitor_expression = str(visitor["expression"]["type"])
            new_expression = visitor_expression != self.last_visitor_expression
            if visitor_id in audible_ids and new_expression:
                # Every nearby villager acknowledges a new emote.  Direct messages are
                # permitted only within hearing range, which keeps the response local.
                emote_reply = self.EMOTE_RESPONSES.get(visitor_expression)
                if emote_reply is not None:
                    self.talk_steps_remaining = max(
                        self.talk_steps_remaining, self.EMOTE_RESPONSE_SECONDS
                    )
                    self.pending_replies[visitor_id] = emote_reply
                    self.farewell_recipients.add(visitor_id)
                    responded_to_emote = True

            if self.is_spokesperson and visitor_id in audible_ids:
                # The spokesperson turns a first wave into the longer numbered conversation.
                if (
                    new_expression
                    and visitor_expression == "wave"
                    and visitor_id not in self.greeted_visitors
                ):
                    self.pending_greetings.add(visitor_id)
                    self.talk_steps_remaining = max(self.talk_steps_remaining, self.TALK_SECONDS)
                    self.farewell_recipients.add(visitor_id)
        self.last_visitor_expression = visitor_expression
        here_cell = layout.cell_at(observation, here)

        if self.talk_steps_remaining > 0:
            self.talk_steps_remaining -= 1
            self.task = "talking with a traveler"
            if self.talk_steps_remaining == 0 and not responded_to_emote:
                for visitor_id in self.farewell_recipients:
                    self.pending_replies[visitor_id] = self.farewell_message
                self.farewell_recipients.clear()
            return action.stand(heading, expression)

        if self.escort_home:
            visitor_id = self.escort_visitor_id
            if self.home_door_cell is None or here_cell is None:
                if visitor_id is not None:
                    self.pending_replies[visitor_id] = "I'm sorry, I cannot find a path to my home."
                self.escort_home = False
                self.escort_visitor_id = None
                self.cell_path = []
                self.route_goal = None
            elif here_cell == self.home_door_cell:
                self.task = "showing a traveler my home"
                self.cell_path = []
                self.route_goal = None
                if visitor_id is not None:
                    self.pending_replies[visitor_id] = "We're here—welcome to my home."
                self.escort_home = False
                self.escort_visitor_id = None
                return action.stand(heading, "wave")
            else:
                self.task = "leading a traveler home"
                if self.route_goal != self.home_door_cell:
                    self.cell_path = self._route(observation, here_cell, self.home_door_cell)
                    self.route_goal = self.home_door_cell
                elif self.cell_path and self.cell_path[0] != here_cell:
                    if len(self.cell_path) > 1 and self.cell_path[1] == here_cell:
                        self.cell_path.pop(0)
                    else:
                        self.cell_path = self._route(observation, here_cell, self.home_door_cell)
                elif not self.cell_path:
                    self.cell_path = self._route(observation, here_cell, self.home_door_cell)
                if len(self.cell_path) > 1:
                    next_position = layout.cell_center(observation, self.cell_path[1])
                    return action.walk(geometry.heading_to(here, next_position), 1.0, "wave")

                if visitor_id is not None:
                    self.pending_replies[visitor_id] = "I'm sorry, I cannot find a path to my home."
                self.escort_home = False
                self.escort_visitor_id = None
                self.cell_path = []
                self.route_goal = None

        if day.phase(observation) == "night":
            self.task = "go home to sleep"
            if self.sleep_cell is None or here_cell is None or here_cell == self.sleep_cell:
                self.task = "sleeping at home"
                return action.stand(heading, "sleep")

            if self.route_goal != self.sleep_cell:
                self.cell_path = self._route(observation, here_cell, self.sleep_cell)
                self.route_goal = self.sleep_cell
            elif self.cell_path and self.cell_path[0] != here_cell:
                if len(self.cell_path) > 1 and self.cell_path[1] == here_cell:
                    self.cell_path.pop(0)
                else:
                    self.cell_path = self._route(observation, here_cell, self.sleep_cell)
            if len(self.cell_path) > 1:
                next_position = layout.cell_center(observation, self.cell_path[1])
                return action.walk(geometry.heading_to(here, next_position), 1.0, expression)

            self.task = "sleeping"
            return action.stand(heading, "sleep")

        if self.path_index < len(self.path) and here_cell is not None:
            stop = self.path[self.path_index]
            self.task = stop["task"]

            if here_cell == stop["cell"]:
                self.path_index += 1
                self.cell_path = []
                self.route_goal = None
                usable = props.usable(observation)
                if stop["kind"] == "rest" and usable is not None and usable["type"] == "bench":
                    return action.stand(heading, "use")
                return action.walk(heading, 0.0, expression)

            if self.route_goal != stop["cell"]:
                self.cell_path = self._route(observation, here_cell, stop["cell"])
                self.route_goal = stop["cell"]
            elif self.cell_path and self.cell_path[0] != here_cell:
                if len(self.cell_path) > 1 and self.cell_path[1] == here_cell:
                    self.cell_path.pop(0)
                else:
                    self.cell_path = self._route(observation, here_cell, stop["cell"])
            elif not self.cell_path:
                self.cell_path = self._route(observation, here_cell, stop["cell"])
            if len(self.cell_path) > 1:
                next_position = layout.cell_center(observation, self.cell_path[1])
                return action.walk(geometry.heading_to(here, next_position), 1.0, expression)

            self.path_index += 1
            self.cell_path = []
            self.route_goal = None
            return action.walk(heading, 0.0, expression)

        if self.path_index >= len(self.path):
            self.task = "finished daily route"
        return action.walk(heading, 0.0, expression)

    def _conversation_reply(self, text: str) -> str:
        """Answer a numbered conversation choice without requiring free-form chat."""

        choice = text.strip()
        answers = {
            "1": self.work_description,
            "2": f"I live in {self.home_description}.",
            "3": f"{self.work_description} I live in {self.home_description}.",
            "4": (
                "The village is busy today: water is being carried, the pump is tended, "
                "and neighbors are meeting by the bench."
            ),
            "5": "Stay on the paths, lend a hand when you can, and greet your neighbors.",
            "6": "Safe travels, friend.",
            "7": "Of course—follow me to my home.",
        }
        if choice == "7" and self.home_door_cell is None:
            return "I'm sorry, I cannot find a path to my home."
        answer = answers.get(choice)
        if answer is None:
            return f"Please choose a number:\n{self.CONVERSATION_MENU}"
        if choice == "6":
            return answer
        return f"{answer}\n\nReply with another number for a new answer."

    def chat(self, inbox: list[dict]) -> list[dict] | None:
        """Welcome waving visitors with numbered conversation choices."""

        replies = dict(self.pending_replies)
        self.pending_replies.clear()
        if self.is_spokesperson:
            replies.update(
                {
                    player_id: f"Hello! I am the village {self.role}.\n{self.CONVERSATION_MENU}"
                    for player_id in self.pending_greetings
                }
            )
            for message in inbox:
                player_id = message.get("from")
                text = message.get("text")
                if not isinstance(player_id, str) or not isinstance(text, str) or not text.strip():
                    continue
                # The playable human is the visitor. Only their messages interrupt this villager.
                if people.is_visitor(player_id):
                    if text.strip() == "7" and self.home_door_cell is not None:
                        self.escort_home = True
                        self.escort_visitor_id = player_id
                        self.farewell_recipients.discard(player_id)
                        self.talk_steps_remaining = self.GUIDE_PAUSE_SECONDS
                    else:
                        self.talk_steps_remaining = max(self.talk_steps_remaining, self.TALK_SECONDS)
                        self.farewell_recipients.add(player_id)
                    replies[player_id] = self._conversation_reply(text)
        self.greeted_visitors.update(self.pending_greetings)
        self.pending_greetings.clear()
        return [{"to": player_id, "text": replies[player_id]} for player_id in sorted(replies)] or None
