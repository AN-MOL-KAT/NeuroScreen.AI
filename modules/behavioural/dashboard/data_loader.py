import json
from pathlib import Path


class DashboardDataLoader:

    def __init__(self, json_path):

        self.json_path = Path(json_path)
        self.data = {}

    # =====================================================
    # LOAD
    # =====================================================

    def load(self):

        if not self.json_path.exists():

            raise FileNotFoundError(
                f"Behaviour report not found:\n"
                f"{self.json_path}"
            )

        with open(
            self.json_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.data = json.load(file)

        return self.data

    # =====================================================
    # PROJECT
    # =====================================================

    def get_project(self):

        return self.data.get(
            "project",
            {}
        )

    # =====================================================
    # ANALYSIS
    # =====================================================

    def get_analysis(self):

        return self.data.get(
            "analysis",
            {}
        )

    # =====================================================
    # VIDEO
    # =====================================================

    def get_video(self):

        return self.get_analysis().get(
            "video",
            {}
        )

    # =====================================================
    # SUMMARY
    # =====================================================

    def get_summary(self):

        return self.get_analysis().get(
            "summary",
            {}
        )

    # =====================================================
    # PEOPLE
    # =====================================================

    def get_people(self):

        return self.get_analysis().get(
            "people",
            {}
        )

    def get_person(self, person_id):

        return self.get_people().get(
            str(person_id),
            {}
        )

    # =====================================================
    # EVENTS
    # =====================================================

    def get_all_events(self):

        events = []

        for person_id, person in self.get_people().items():

            person_events = person.get(
                "events",
                []
            )

            if not isinstance(
                person_events,
                list
            ):
                continue

            for event in person_events:

                if not isinstance(
                    event,
                    dict
                ):
                    continue

                item = dict(event)

                try:
                    item["person_id"] = int(
                        person_id
                    )
                except Exception:
                    item["person_id"] = person_id

                events.append(item)

        events.sort(
            key=lambda x: x.get(
                "time_seconds",
                0
            )
        )

        return events