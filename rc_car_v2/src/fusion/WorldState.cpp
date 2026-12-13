#include "WorldState.h"

namespace rc::fusion {

const char* toString(PolicyMode m) {
    switch (m) {
        case PolicyMode::Manual: return "MANUAL";
        case PolicyMode::SafetyStop: return "SAFETY_STOP";
        case PolicyMode::PersonFollow: return "PERSON_FOLLOW";
    }
    return "?";
}

const char* toString(FollowState f) {
    switch (f) {
        case FollowState::Idle: return "IDLE";
        case FollowState::Following: return "FOLLOWING";
        case FollowState::Waiting: return "WAITING";
    }
    return "?";
}

const char* toString(AebState a) {
    switch (a) {
        case AebState::Off: return "OFF";
        case AebState::Armed: return "ARMED";
        case AebState::Braking: return "BRAKING";
        case AebState::Hold: return "HOLD";
    }
    return "?";
}

}  // namespace rc::fusion
